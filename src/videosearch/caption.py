"""Short visual caption per clip with Qwen3-VL-2B-Instruct.

The caption describes what is seen (people, objects, setting, actions, type of
footage). It feeds keyword search, the optional text-only reranker and the
results page, but is not part of the embedding input, so captions can be
skipped at ingest and back-filled later without re-embedding.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np

from . import frames
from .audio import LANGUAGE_NAMES

log = logging.getLogger(__name__)

MODEL = "Qwen/Qwen3-VL-2B-Instruct"
FRAMES = 8              # evenly spaced frames per clip
FRAME_MAX_SIDE = 768
MAX_NEW_TOKENS = 120    # greedy decoding
PROMPT = (
    "Describe what is visually shown in this video for a search index, in 2-3 sentences. "
    "Mention the people or characters, objects, setting, actions and the type of footage "
    "(e.g. video game, screen recording, selfie video). Do not transcribe any on-screen text."
)


# --------------------------------------------------------------------------- rich caption

# The rich caption: the captioner sees the frames plus what is known from the other stages
# (transcript, on-screen text, audio notes) and writes one plain description of the clip.
# Rules are short imperative lines because a 2B model follows them better than prose.
RICH_MAX_NEW_TOKENS = 160   # greedy decoding
TRANSCRIPT_MAX_CHARS = 700  # of the transcript given to the captioner
OCR_MAX_CHARS = 300
RICH_INSTRUCTION = (
    "Write a description of this video clip for a search index, as plain prose in 2-3 sentences.\n"
    "Rules:\n"
    "- Describe only what is visible in the frames: people, objects, setting, actions. Do not "
    "guess feelings, intentions or anything outside the frames.\n"
    "- Say what is spoken by summarising the transcript (in English if it is in another "
    "language). Add nothing that is not in it.\n"
    "- Say how it sounds (speed, loudness, mood, energy) only as the sound facts say it. If "
    "there are no sound facts, say nothing about how it sounds or about the mood.\n"
    "- Do not name people, apps, games or brands unless the name is in the transcript or the "
    "on-screen text.\n"
    "- Never mention the transcript, the on-screen text, the sound facts or these rules; "
    "just describe the clip."
)


def shorten(text: str | None, limit: int) -> str:
    """Whitespace-normalised `text`, cut at a word boundary (or hard, for text without spaces)
    to at most `limit` characters plus an ellipsis."""
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    cut = text[:limit]
    if " " in cut[limit // 2:]:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:.") + " ..."


def rich_prompt(transcript: str | None, language: str | None, ocr_text: str | None,
                notes: str | None) -> str:
    """The captioner's text prompt: what is known besides the frames (the audio notes as a
    short list of facts), then the instruction."""
    lines = []
    speech = shorten(transcript, TRANSCRIPT_MAX_CHARS)
    if speech:
        lines.append(f"Transcript ({language}): {speech}" if language else f"Transcript: {speech}")
    on_screen = shorten(ocr_text, OCR_MAX_CHARS)
    if on_screen:
        lines.append(f"On-screen text: {on_screen}")
    facts = [f.strip() for f in (notes or "").split(";") if f.strip()]
    lines.append("Sound facts:\n" + "\n".join(f"- {f}" for f in facts) if facts
                 else "Sound facts: none")
    return "Known about this clip besides the frames:\n" + "\n".join(lines) + "\n\n" + RICH_INSTRUCTION


# Sentences that talk about the inputs instead of the clip.
_META = re.compile(
    r"\b(transcripts?|audio notes?|sound facts?|on[- ]screen text|the (?:given |provided )?"
    r"(?:frames|inputs?)|notes (?:indicate|suggest|say|state|mention))\b", re.IGNORECASE)
# Claims about how a clip sounds or feels. The audio notes are the only source, so each is
# dropped unless the notes carry the matching fact (None: never supported, the notes hold no mood).
_CLAIMS = (
    (re.compile(r"\b(excited|excitement|energetic|energy|lively|intense|animated)\b", re.I),
     re.compile(r"excited|shouting|screaming")),
    (re.compile(r"\b(loud|loudly|quiet|quietly|forceful|forcefully|shouting|shouts?|yelling)\b", re.I),
     re.compile(r"loud|quiet|shouting|screaming")),
    (re.compile(r"\b(fast[- ]paced|rapid|rapidly|quickly|quick|fast)\b", re.I),
     re.compile(r"fast")),
    (re.compile(r"\b(slow[- ]paced|slowly|slow)\b", re.I), re.compile(r"slow")),
    (re.compile(r"\b(pace|speed|tempo)\b", re.I), re.compile(r"fast|slow")),
    (re.compile(r"\b(mood|atmosphere|vibe|tone|tense|urgent|serious|light-?hearted|playful|comedic|"
                r"humorous|surprised|concerned|worried|confused|frustrated|angry|annoyed)\b", re.I),
     None),
)
_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9&']*")
MAX_SENTENCES = 4
_ALLOWED_NAMES = frozenset({"I", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday",
                            "Sunday"} | set(LANGUAGE_NAMES.values()))
_SIMILAR = 0.6        # word overlap (Jaccard) at which a sentence repeats an earlier one


def _words(sentence: str) -> set[str]:
    return set(re.findall(r"\w+", sentence.lower()))


def _unknown_names(sentence: str, known: str) -> list[str]:
    """Capitalised words inside the sentence (not its first word) that occur in none of the
    inputs: guessed names of people, apps, games and brands. Quoted text is left alone (it is
    on-screen text, or its translation)."""
    haystack = known.lower()
    unquoted = re.sub(r"\"[^\"]*\"|\u201c[^\u201d]*\u201d", " ", sentence)  # quotes: text or its translation
    names = (w.removesuffix("'s") for w in _TOKEN.findall(unquoted)[1:] if w[0].isupper())
    return [w for w in names if w.lower() not in haystack and w not in _ALLOWED_NAMES]


def clean_caption(text: str, notes: str | None, known_text: str = "") -> tuple[str, list[str]]:
    """Post-check of a rich caption. Drops sentences that mention the inputs ("the audio notes
    indicate ..."), state mood, loudness or pace that the audio notes do not support, or name
    something (capitalised word inside the sentence) that is in none of `known_text` (transcript
    and on-screen text) or the notes; also a sentence cut off by the token limit, repeats of an
    earlier sentence (greedy decoding can loop) and anything past `MAX_SENTENCES`. Returns the
    cleaned text and the dropped sentences. When nothing would be left, the text is returned as it
    was (the dropped sentences are still reported)."""
    notes = notes or ""
    known = f"{known_text} {notes}"
    sentences = [x for x in re.split(r"(?<=[.!?])\s+|(?<=[.!?][\"\u201d])\s+(?=[A-Z0-9])", text.strip()) if x]
    kept, dropped, seen = [], [], []
    for i, sent in enumerate(sentences):
        cut_off = i == len(sentences) - 1 and i > 0 and sent[-1] not in ".!?\"'"
        words = _words(sent)
        repeat = any(len(words & w) / max(len(words | w), 1) >= _SIMILAR for w in seen)
        bad = (cut_off or repeat or _META.search(sent)
               or any(claim.search(sent) and not (ok and ok.search(notes)) for claim, ok in _CLAIMS)
               or _unknown_names(sent, known))
        if bad or len(kept) >= MAX_SENTENCES:
            dropped.append(sent)
        else:
            kept.append(sent)
            seen.append(words)
    if not kept:
        return text.strip(), dropped
    return " ".join(kept), dropped


class Captioner:
    def __init__(self, device: str = "cuda"):
        import torch
        import transformers
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        transformers.logging.set_verbosity_error()
        transformers.logging.disable_progress_bar()  # "Loading weights" bar on the console
        self.torch = torch
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device).eval()
        self.processor = AutoProcessor.from_pretrained(MODEL)
        self.device = device

    def caption(self, images: list[np.ndarray], fps: float, prompt: str | None = None,
                max_new_tokens: int | None = None) -> str:
        """Caption a clip from its BGR frames, sampled at `fps` frames per second.

        `prompt` and `max_new_tokens` replace the defaults (the experiments use them)."""
        from PIL import Image
        from qwen_vl_utils import process_vision_info

        video = [Image.fromarray(img[:, :, ::-1]) for img in images]
        msgs = [{"role": "user", "content": [
            {"type": "video", "video": video, "sample_fps": fps},
            {"type": "text", "text": prompt or PROMPT},
        ]}]
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        _, videos, video_kwargs = process_vision_info(
            msgs, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True)
        videos, metadata = map(list, zip(*videos))
        inputs = self.processor(text=[text], videos=videos, video_metadata=metadata,
                                do_resize=False, return_tensors="pt", **video_kwargs).to(self.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens or MAX_NEW_TOKENS, do_sample=False)
        new_tokens = out[0, inputs["input_ids"].shape[1]:]
        return self.processor.decode(new_tokens, skip_special_tokens=True).strip()


def load_model() -> Captioner:
    return Captioner()


def caption_clip(captioner, path: Path, start: float, end: float, prompt: str | None = None,
                 max_new_tokens: int | None = None) -> str:
    images = frames.clip_frames(path, start, end, FRAMES, FRAME_MAX_SIDE)
    if not images:
        raise RuntimeError(f"no frames decoded for {start:.2f}-{end:.2f}s")
    if prompt is None and max_new_tokens is None:  # the stage's call, as before
        return captioner.caption(images, len(images) / (end - start))
    return captioner.caption(images, len(images) / (end - start), prompt=prompt,
                             max_new_tokens=max_new_tokens)
