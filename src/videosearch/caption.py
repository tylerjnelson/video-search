"""Short visual caption per clip, and the small captioner model for the other stages.

The ingest caption stage uses the 8B vision model of the names stage (`names.Namer`): it sees
eight frames in time order and describes what is seen (people, what they do, setting, type of
footage, a brief quote of meaningful on-screen text) in the order it happens. The caption is
part of the embedding text, feeds keyword search and the results page, and is a required
ingest stage. The 2B model (`Captioner`, Qwen3-VL-2B-Instruct) serves the subjects, actions and
mouth stages and the experiments; the helpers further down (rich caption, speech summary,
English rendering) belong to the experiments.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np

from . import frames, names
from .audio import LANGUAGE_NAMES

log = logging.getLogger(__name__)

MODEL = "Qwen/Qwen3-VL-2B-Instruct"
FRAMES = 8              # evenly spaced frames per clip
FRAME_MAX_SIDE = 768

# The ingest stage's caption: the 8B model sees the frames as separate images, in time order,
# and describes them in the order things happen. Frames alone: no transcript or audio notes in
# the prompt. Greedy decoding.
CAPTION_MODEL = names.NAMER_MODEL
CAPTION_FRAMES = 8
CAPTION_FRAME_MAX_SIDE = 640
CAPTION_MAX_NEW_TOKENS = 160
CAPTION_PROMPT = (
    "These are frames from one video clip, in time order. Describe what is visually shown for "
    "a search index, in 2-3 sentences, in the order it happens (first ..., then ...). Mention "
    "the people, animals or characters, what they do, the setting and the type of footage "
    "(e.g. video game, screen recording, selfie video). Say what is playing on any screen or "
    "TV in view. Mention any sudden event. When a meaningful caption or message is visible on "
    "screen, quote it briefly; skip usernames, handles and watermarks."
)

# The 2B model's visual prompt (the experiments' visual caption and the default of
# `Captioner.caption`).
VISUAL_MAX_NEW_TOKENS = 140   # greedy decoding
VISUAL_PROMPT = (
    "Describe what is visually shown in this video for a search index, in 2-3 sentences. "
    "Mention the people or characters, what they do, the setting and the type of footage "
    "(e.g. video game, screen recording, selfie video). When a meaningful caption or message "
    "is visible on screen, quote it briefly; skip usernames, handles and watermarks."
)
PROMPT = VISUAL_PROMPT
MAX_NEW_TOKENS = VISUAL_MAX_NEW_TOKENS

# The subjects stage: the same model and frames, one short list of the main things in the clip
# (normalised by `subjects.normalize_subjects`). Short imperative rules, greedy decoding.
SUBJECTS_MAX_NEW_TOKENS = 30
SUBJECTS_PROMPT = (
    "List the main subjects of this video clip, most prominent first.\n"
    "Rules:\n"
    "- Reply with one line of 1 to 5 different items separated by commas. No numbering, no "
    "other text.\n"
    "- Each item is a short plain common noun or noun phrase of 1-3 words.\n"
    "- Name only what the clip is mainly about, such as an animal, a kind of person, a "
    "character, a main object or a vehicle. Skip rooms, floors, walls, sky, furniture, "
    "clothing and body parts.\n"
    "- When the footage is a recognisable kind of thing, name it: \"minecraft\", "
    "\"video game\", \"anime character\".\n"
    "- No adjectives about mood, style, feelings, camera work or colours. No words like "
    "\"background\".\n"
    "- Only list what you clearly see. Never guess.\n"
    "- Use the simplest common word: \"cat\", not \"kitten\" or \"tabby\"; \"dog\", not "
    "\"golden retriever\"; \"man\", not \"gentleman\"."
)

# The actions stage: who does what, as short phrases, plus a separate yes/no mouth question.
# A mouth example must stay out of the actions prompt: it makes the model say it for almost
# every animal clip.
ACTIONS_MAX_NEW_TOKENS = 50
ACTIONS_PROMPT = (
    "List up to 5 actions clearly visible in this video as short phrases of subject + verb "
    "(for example: 'dog running', 'woman singing', 'cat eating'). Comma-separated, nothing else."
)
MOUTH_MAX_NEW_TOKENS = 25
MOUTH_PROMPT = (
    "Answer yes or no: is any person or animal in this video singing, talking, or moving its "
    "mouth as if speaking? If yes, say who."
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
    "- When there is speech, write one sentence that summarises what is said, in English "
    "(whatever the language of the transcript). Add nothing that is not in it.\n"
    "- When there is meaningful on-screen text (a caption or message, not a handle or "
    "watermark), quote it briefly.\n"
    "- Say how it sounds (speed, loudness, mood, energy) only as the sound facts say it. If "
    "there are no sound facts, say nothing about how it sounds or about the mood.\n"
    "- Do not name people, apps, games or brands unless the name is in the transcript or the "
    "on-screen text.\n"
    "- Never mention the transcript, the sound facts or these rules; "
    "just describe the clip."
)


# --------------------------------------------------------------------------- composed pieces

# The `composed` experiment builds the embedding text from separate, simpler calls: a visual
# caption from the frames alone (now the ingest stage's caption), and a speech summary from the
# transcript alone (text-only).
SPEECH_MAX_NEW_TOKENS = 80
SPEECH_TRANSCRIPT_MAX_CHARS = 1500
SPEECH_PROMPT = (
    "Transcript ({language}):\n{transcript}\n\n"
    "Summarise in 1-2 English sentences what is said and what it is about. "
    "Plain description, no preamble."
)
LYRICS_PROMPT = (
    "Song lyrics ({language}):\n{transcript}\n\n"
    "Say in one short English sentence what the song is about. Plain description, no preamble."
)

# `composed_tr`: a plain English rendering of non-English speech only (English clips get none).
TR_MAX_NEW_TOKENS = 60
TR_REPETITION_PENALTY = 1.15
TR_MAX_SENTENCES = 2
_TR_RULES = ("Do not describe feelings, tone, mood or intentions unless the words themselves say "
             "them. Do not add facts that are not in the words. No preamble.")
TR_PROMPT = (
    "Transcript ({language}):\n{transcript}\n\n"
    "State in English, in at most 2 short sentences, what is said and what it is about, "
    "plainly. " + _TR_RULES
)
TR_LYRICS_PROMPT = (
    "Song lyrics ({language}):\n{transcript}\n\n"
    "State in English, in one short sentence, what the lyrics say, plainly. " + _TR_RULES
)


def speech_prompt(transcript: str, language: str | None, singing: bool = False) -> str:
    """Text-only prompt for the speech summary (the transcript cut at a word boundary)."""
    template = LYRICS_PROMPT if singing else SPEECH_PROMPT
    return template.format(language=language or "unknown language",
                           transcript=shorten(transcript, SPEECH_TRANSCRIPT_MAX_CHARS))


def tr_prompt(transcript: str, language: str | None, singing: bool = False) -> str:
    """Text-only prompt for the English rendering of non-English speech."""
    template = TR_LYRICS_PROMPT if singing else TR_PROMPT
    return template.format(language=language or "unknown language",
                           transcript=shorten(transcript, SPEECH_TRANSCRIPT_MAX_CHARS))


def clean_translation(text: str, max_sentences: int = TR_MAX_SENTENCES) -> str:
    """At most `max_sentences` sentences: an exact repeat of an earlier sentence is dropped, and
    so is a last fragment the token limit cut off (when something complete precedes it)."""
    sentences = [x for x in re.split(r"(?<=[.!?])\s+", " ".join(text.split())) if x]
    if len(sentences) > 1 and sentences[-1][-1] not in ".!?\"'\u201d":
        sentences.pop()
    kept: list[str] = []
    for sent in sentences:
        if sent not in kept:
            kept.append(sent)
    return " ".join(kept[:max_sentences])


def is_singing(notes: str | None) -> bool:
    return "singing" in (notes or "").lower()


def clean_visual(text: str) -> str:
    """Visual caption without sentences that mention inputs the call never had (a tiny
    check: nothing else is removed). The original text when nothing would be left."""
    sentences = [x for x in re.split(r"(?<=[.!?])\s+", text.strip()) if x]
    kept = [x for x in sentences if not _META.search(x)]
    return " ".join(kept) if kept else text.strip()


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


# Phrases that give away the inputs. Describing text that is visible on screen is fine and is
# rewritten ("The on-screen text reads X" -> "A caption on screen reads X").
_META = re.compile(r"\b(transcripts?|audio notes?|sound facts?|the notes|according to the)\b", re.I)
_ONSCREEN = ((re.compile(r"(^|[.!?]\s+)The on[- ]screen text\b"), r"\1A caption on screen"),
             (re.compile(r"\b(the) on[- ]screen text\b", re.I), r"\1 caption on screen"),
             (re.compile(r"\bon[- ]screen text\b", re.I), "text on screen"))

# Words that say how a clip sounds or feels, each with the note that supports it. A word whose
# note is absent is unsupported; `None` means the notes never carry it (they hold no mood).
_CLAIM_WORDS = (
    (r"excited|excitedly|excitement|energetic|energetically|energy|animated|lively|enthusiastic|"
     r"enthusiastically|enthusiasm", r"excited|shouting|screaming"),
    (r"fast[- ]paced|fast|rapid|rapidly|quick|quickly", r"fast"),
    (r"slow[- ]paced|slow|slowly", r"slow"),
    (r"loud|loudly|shouting|shouts?|shouted|yelling|yells?|yelled", r"loud|shouting|screaming"),
    (r"quiet|quietly|softly", r"quiet|whispering"),
    (r"pace|speed|tempo", r"fast|slow"),
    (r"mood|atmosphere|vibe|tone|tense|urgent|serious|seriously|aggressive|aggressively|angry|"
     r"angrily|sad|sadly|surprised|surprise|concerned|worried|confused|frustrated|annoyed|"
     r"humorous|humorously|comedic|playful|light-?hearted|forceful|forcefully|intense|intensely|"
     r"emotional|passionate|upbeat|dramatic|funny", None),
)
_CLAIMS = tuple((re.compile(rf"\b({words})\b", re.I), re.compile(ok) if ok else None)
                for words, ok in _CLAIM_WORDS)
# "in a serious tone", "with a surprised expression": removable as a whole.
_MANNER = re.compile(r"(?:,\s*)?\b(?:in|with)\s+(?:an?|the)\s+(?:[\w-]+\s+){0,3}?"
                     r"(?:tone|manner|voice|expression|mood|atmosphere|way|style|look)\b", re.I)
_SPEECH_SUMMARY = re.compile(r"\b(says?|said|saying|talks?|talking|speaks?|speaking|discuss\w*|"
                             r"explains?|explaining|asks?|asking|tells?|telling|about)\b|\"", re.I)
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
    unquoted = re.sub(r"\"[^\"]*\"|\u201c[^\u201d]*\u201d", " ", sentence)
    names = (w.removesuffix("'s") for w in _TOKEN.findall(unquoted)[1:] if w[0].isupper())
    return [w for w in names if w.lower() not in haystack and w not in _ALLOWED_NAMES]


def _unsupported(sentence: str, notes: str) -> list[str]:
    """Claim words in `sentence` that the audio notes do not support."""
    return [m.group(0) for claim, ok in _CLAIMS for m in claim.finditer(sentence)
            if not (ok and ok.search(notes))]


def _tidy(sentence: str) -> str:
    sentence = re.sub(r"\s+([,.;!?])", r"\1", re.sub(r"\s{2,}", " ", sentence)).strip(" ,;")
    sentence = re.sub(r"^(?:and|but|while)\s+", "", sentence)
    return sentence if sentence[-1:] in ".!?\"" else sentence + "."


def _strip_claims(sentence: str, notes: str) -> str | None:
    """`sentence` without its unsupported claim words, or None when nothing supported is left.

    Removes whole manner phrases ("in a serious tone"), then words inside comma or "and" lists
    (", loud", "and loud", "loud,"). A sentence that still holds a claim is dropped, unless it
    summarises speech: there the bare words go (a quote or "says ..." stays)."""
    for m in list(_MANNER.finditer(sentence))[::-1]:
        if _unsupported(m.group(0), notes):
            sentence = sentence[:m.start()] + sentence[m.end():]
    for word in _unsupported(sentence, notes):
        w = re.escape(word)
        for pat in (rf",\s*(?:and\s+)?{w}\b", rf"\s+and\s+{w}\b", rf"\b{w}\s*,\s*", rf"\b{w}\s+and\s+"):
            sentence, n = re.subn(pat, " ", sentence, count=1, flags=re.I)
            if n:
                break
    if _unsupported(sentence, notes):
        if not _SPEECH_SUMMARY.search(sentence):
            return None
        for word in _unsupported(sentence, notes):
            sentence = re.sub(rf"\b{re.escape(word)}\b\s*,?", "", sentence, count=1, flags=re.I)
    return _tidy(sentence) if len(_words(sentence)) >= 3 else None


def clean_caption(text: str, notes: str | None, known_text: str = "") -> tuple[str, list[str]]:
    """Post-check of a rich caption.

    * "The on-screen text reads ..." becomes "A caption on screen reads ...".
    * A sentence that mentions the inputs (transcript, audio notes, sound facts) is dropped.
    * Mood, energy, loudness and pace words that the audio notes do not support are removed
      with their clause or list entry (see `_strip_claims`); a sentence with nothing supported
      left is dropped.
    * A sentence naming something (a capitalised word inside it, quoted text aside) that is in
      none of `known_text` (transcript and on-screen text) or the notes is dropped.
    * Also dropped: a sentence cut off by the token limit, repeats of an earlier sentence
      (greedy decoding can loop) and anything past `MAX_SENTENCES`.

    Returns the cleaned text and the sentences dropped or changed (as written). When nothing
    would be left, the original text is returned."""
    notes = (notes or "").lower()
    known = f"{known_text} {notes}"
    for pat, repl in _ONSCREEN:
        text = pat.sub(repl, text)
    sentences = [x for x in re.split(r"(?<=[.!?])\s+|(?<=[.!?][\"\u201d])\s+(?=[A-Z0-9])", text.strip()) if x]
    kept, dropped, seen = [], [], []
    for i, sent in enumerate(sentences):
        cut_off = i == len(sentences) - 1 and i > 0 and sent[-1] not in ".!?\"'"
        if cut_off or _META.search(sent) or _unknown_names(sent, known):
            dropped.append(sent)
            continue
        fixed = _strip_claims(sent, notes)
        words = _words(fixed or "")
        repeat = any(len(words & w) / max(len(words | w), 1) >= _SIMILAR for w in seen)
        if fixed is None or repeat or len(kept) >= MAX_SENTENCES:
            dropped.append(sent)
            continue
        if fixed != sent:
            dropped.append(sent)          # reported: the sentence was changed
        kept.append(fixed)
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

    def generate_text(self, prompt: str, max_new_tokens: int,
                      repetition_penalty: float | None = None) -> str:
        """Greedy text-only reply (no frames) to `prompt`; `repetition_penalty` (e.g. 1.15) is
        passed to `generate` when given."""
        msgs = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], return_tensors="pt").to(self.device)
        extra = {"repetition_penalty": repetition_penalty} if repetition_penalty else {}
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      **extra)
        return self.processor.decode(out[0, inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True).strip()


def load_model() -> Captioner:
    return Captioner()


def caption_clip(captioner, path: Path, start: float, end: float, prompt: str | None = None,
                 max_new_tokens: int | None = None) -> str:
    images = frames.clip_frames(path, start, end, FRAMES, FRAME_MAX_SIDE)
    if not images:
        raise RuntimeError(f"no frames decoded for {start:.2f}-{end:.2f}s")
    return captioner.caption(images, len(images) / (end - start), prompt=prompt,
                             max_new_tokens=max_new_tokens)


def stage_caption_clip(namer, path: Path, start: float, end: float) -> str:
    """The raw caption of one clip from the 8B model (`CAPTION_FRAMES` frames in time order)."""
    images = frames.clip_frames(path, start, end, CAPTION_FRAMES, CAPTION_FRAME_MAX_SIDE)
    if not images:
        raise RuntimeError(f"no frames decoded for {start:.2f}-{end:.2f}s")
    return namer.name(images, CAPTION_PROMPT, CAPTION_MAX_NEW_TOKENS)


def subjects_clip(captioner, path: Path, start: float, end: float) -> str:
    """The model's raw subjects reply for one clip (same frames as the caption)."""
    return caption_clip(captioner, path, start, end, prompt=SUBJECTS_PROMPT,
                        max_new_tokens=SUBJECTS_MAX_NEW_TOKENS)


def prompts_clip(captioner, path: Path, start: float, end: float,
                 prompts: list[tuple[str, int]]) -> list[str]:
    """Raw replies to several `(prompt, max_new_tokens)` pairs for one clip; the frames are
    decoded once and shared by all prompts."""
    images = frames.clip_frames(path, start, end, FRAMES, FRAME_MAX_SIDE)
    if not images:
        raise RuntimeError(f"no frames decoded for {start:.2f}-{end:.2f}s")
    fps = len(images) / (end - start)
    return [captioner.caption(images, fps, prompt=p, max_new_tokens=n) for p, n in prompts]


def actions_clip(captioner, path: Path, start: float, end: float) -> str:
    """The model's raw actions reply for one clip (same frames as the caption)."""
    return prompts_clip(captioner, path, start, end,
                        [(ACTIONS_PROMPT, ACTIONS_MAX_NEW_TOKENS)])[0]


def mouth_clip(captioner, path: Path, start: float, end: float) -> str:
    """The model's raw yes/no reply to the mouth question for one clip."""
    return prompts_clip(captioner, path, start, end, [(MOUTH_PROMPT, MOUTH_MAX_NEW_TOKENS)])[0]


def actions_and_mouth_clip(captioner, path: Path, start: float, end: float) -> tuple[str, str]:
    """Both raw replies (actions, mouth) for one clip from one frame decode."""
    a, m = prompts_clip(captioner, path, start, end, [
        (ACTIONS_PROMPT, ACTIONS_MAX_NEW_TOKENS), (MOUTH_PROMPT, MOUTH_MAX_NEW_TOKENS)])
    return a, m
