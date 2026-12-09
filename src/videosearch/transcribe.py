"""Speech-to-text and spoken-language ID with faster-whisper.

- Audio is decoded by FFmpeg to 16 kHz mono and passed to Whisper as a NumPy
  array. There is no VAD filter: it drops sung vocals and short exclamations.
- Without VAD, Whisper invents stock phrases ("Thank you.") on silence, music
  and noise, but then reports a low language probability. The hallucination
  guard discards a transcript when the language probability is below
  `MIN_LANG_PROB`, or when every segment is a known stock phrase. The
  language is then stored as "unknown".
- Two models listen to every file: `MODEL` (large-v3) and `SECOND_MODEL` (large-v3-turbo). They
  disagree on most files and neither is always right. `choose_main` picks one transcript as the
  main one (clip text, language); the other's words that the main lacks are kept as the clip's
  "also heard" text (`heard_text`), which is searchable and part of the embedding text.
- Both models invent credit lines ("Subtitles by ...", "Intro Music", music symbols). Segments
  like that are dropped from any transcript (`is_credit_line`).
"""

from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

MODEL = "large-v3"             # the main transcript, unless `choose_main` prefers the second
SECOND_MODEL = "large-v3-turbo"
TRANSLATE_MODEL = "large-v3"   # Whisper's translate task (speech to English text)
SAMPLE_RATE = 16000
MIN_LANG_PROB = 0.5
UNKNOWN = "unknown"

# Phrases Whisper emits on silence, music or noise (compared after normalising).
STOCK_PHRASES = {
    "you",
    "thank you",
    "thanks",
    "thank you very much",
    "thank you so much",
    "thanks for watching",
    "thank you for watching",
    "thanks for watching and see you next time",
    "please subscribe",
    "bye",
    "bye bye",
    "music",
    "applause",
    # invented on instrumental music
    "we'll be right back",
    "we will be right back",
    "i'll be right back",
    "i'll see you next time",
    "see you next time",
    "we'll see you next time",
    "thank you for listening",
    "intro music",
    "outro music",
    "transcription by castingwords",
    "to be continued",
    "subtitles by the amaraorg community",
    "ご視聴ありがとうございました",
    "字幕by索兰娅",
    "谢谢观看",
    "продолжение следует",
}

# Credit lines Whisper writes on silence, music or noise, also inside real speech: a segment
# that starts with one of these prefixes, or is exactly one of the phrases (compared after
# `_words`: casefolded, punctuation turned into single spaces).
CREDIT_PREFIXES = (
    "subtitles by", "subtitled by", "subtitles made by", "captions by", "captioned by",
    "teksting av", "tekstet av", "undertekster av", "untertitel von", "untertitelung",
    "sous titres", "subtitulos por", "legendas por",
    "transcription by", "transcribed by", "translated by", "translation by",
)
CREDIT_PHRASES = {"intro music", "outro music"}
MUSIC_SYMBOLS = "♪♫♬🎵🎶🎼"

_NON_WORD = re.compile(r"[^\w]+", re.UNICODE)


def load_model(name: str = MODEL):
    # torch must be imported first so the CUDA 12 libraries it ships are loaded
    # before CTranslate2 looks for them.
    import torch  # noqa: F401
    from faster_whisper import WhisperModel

    return WhisperModel(name, device="cuda", compute_type="float16")


def extract_audio(path: Path) -> np.ndarray:
    """Decode the first audio stream to 16 kHz mono float32 in [-1, 1]."""
    proc = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
            "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "-",
        ],
        capture_output=True,
        check=False,
        process_group=0,  # Ctrl-C in the terminal stops the run, not this decode
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg audio decode failed: {proc.stderr.decode(errors='replace').strip()}")
    return np.frombuffer(proc.stdout, np.int16).astype(np.float32) / 32768.0


def normalise(text: str) -> str:
    """Lower-case, with punctuation and spaces removed (so CJK and Latin compare alike)."""
    return _NON_WORD.sub("", text.casefold()).replace("_", "")


_STOCK = {normalise(p) for p in STOCK_PHRASES}


def is_stock_phrase(text: str) -> bool:
    """True for empty text and for a known stock phrase (see `STOCK_PHRASES`)."""
    n = normalise(text)
    return not n or n in _STOCK


def _words(text: str) -> str:
    """Casefolded text with every run of punctuation and spaces turned into one space."""
    return _NON_WORD.sub(" ", text.casefold().replace("_", " ")).strip()


def is_credit_line(text: str) -> bool:
    """True for a segment that is a subtitle or credit hallucination ("Subtitles by ...",
    "Teksting av ...", "Transcription by ...", "Translated by ...", "Intro Music", or only music
    symbols). Ordinary stock phrases such as "Thank you." are not credit lines."""
    t = text.strip()
    w = _words(t)
    if not w:   # no letters or digits: a credit line only when it holds music symbols
        return any(c in t for c in MUSIC_SYMBOLS)
    return w in CREDIT_PHRASES or any(w == p or w.startswith(p + " ") for p in CREDIT_PREFIXES)


def drop_credit_lines(segments: list[dict]) -> tuple[list[dict], list[dict]]:
    """(kept segments, dropped credit-line segments)."""
    kept, dropped = [], []
    for s in segments:
        (dropped if is_credit_line(s["text"]) else kept).append(s)
    return kept, dropped


def hallucination_reason(segments: list[dict], language_prob: float) -> str | None:
    """Why a transcript should be discarded, or None to keep it."""
    if not segments:
        return None
    if language_prob < MIN_LANG_PROB:
        return f"language probability {language_prob:.2f} < {MIN_LANG_PROB}"
    if all(normalise(s["text"]) in _STOCK or not normalise(s["text"]) for s in segments):
        return "stock phrase only"
    return None


def _run_whisper(model: Any, audio: np.ndarray, word_timestamps: bool) -> tuple[list[dict], Any]:
    segs, info = model.transcribe(
        audio,
        beam_size=5,
        vad_filter=False,
        condition_on_previous_text=False,
        word_timestamps=word_timestamps,
    )
    segments = [
        {
            "start": round(s.start, 3),
            "end": round(s.end, 3),
            "text": s.text.strip(),
            "words": [
                {"start": round(w.start, 3), "end": round(w.end, 3), "word": w.word}
                for w in (s.words or [])
            ],
        }
        for s in segs  # a generator: the decoding (and any alignment error) happens here
    ]
    return segments, info


def transcribe(model: Any, audio: np.ndarray) -> dict:
    """Run Whisper and return the `transcript.json` content."""
    if audio.size < SAMPLE_RATE // 10:  # under 0.1 s of audio: nothing to transcribe
        return {"language": UNKNOWN, "language_prob": 0.0, "segments": [], "discarded": None}

    try:
        segments, info = _run_whisper(model, audio, word_timestamps=True)
    except IndexError as e:
        # faster-whisper's word alignment can crash on a segment without text tokens
        # ("boolean index did not match indexed array"). Redo without word times: the
        # segments are then placed in clips by their own start and end (`clip_text`).
        log.warning("word timing failed (%s), transcribing without word times", e)
        segments, info = _run_whisper(model, audio, word_timestamps=False)
    result = {
        "language": info.language,
        "language_prob": round(float(info.language_probability), 3),
        "segments": segments,
        "discarded": None,
    }
    segments, credits = drop_credit_lines(segments)
    result["segments"] = segments
    reason = hallucination_reason(segments, info.language_probability)
    if credits and not segments:
        reason = "credit lines only"
    if reason:
        result["discarded"] = {
            "reason": reason, "text": " ".join(s["text"] for s in segments + credits)}
        result["segments"] = []
        result["language"] = UNKNOWN
    elif not segments:
        result["language"] = UNKNOWN
    return result


def choose_main(first: dict, second: dict) -> tuple[bool, str]:
    """(use the second transcript as the main one, why) for the results of `MODEL` (`first`) and
    `SECOND_MODEL` (`second`). The first is the main one unless

    * it was discarded (see `hallucination_reason`) and the second was not, or
    * both found speech in different languages and the first is less sure of its language
      (an odd language guessed for a clip in another one gives garbage text).
    """
    if first["discarded"] and not second["discarded"]:
        return True, f"{SECOND_MODEL}: {MODEL} discarded ({first['discarded']['reason']})"
    if (first["segments"] and second["segments"] and first["language"] != second["language"]
            and first["language_prob"] < second["language_prob"]):
        return True, (f"{SECOND_MODEL}: languages differ, {MODEL} less sure "
                      f"({first['language']} {first['language_prob']:.2f} vs "
                      f"{second['language']} {second['language_prob']:.2f})")
    return False, MODEL


def transcribe_both(first_model: Any, second_model: Any, audio: np.ndarray) -> dict:
    """The `transcript.json` content: the main transcript at the top level (as `transcribe`
    returns it), plus `main_model`, `choice` (why that model) and `second` (the other model's
    `model`, `language`, `language_prob`, `segments`, `discarded`)."""
    first = transcribe(first_model, audio)
    second = transcribe(second_model, audio)
    swap, choice = choose_main(first, second)
    main, other = (second, first) if swap else (first, second)
    main_name, other_name = (SECOND_MODEL, MODEL) if swap else (MODEL, SECOND_MODEL)
    return {**main, "main_model": main_name, "choice": choice, "second": {"model": other_name, **other}}


_UNSPACED = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\u0e00-\u0e7f]")


def heard_text(transcript: dict, start: float, end: float) -> str:
    """Words the second transcript has in [start, end] (by word midpoint, as `clip_text`) that the
    main transcript's text for the span lacks, in order and without repeats; "" when none, or
    when the second transcript is absent or was discarded.

    Words compare after `normalise`. A word in a script written without spaces (Han, kana,
    Hangul, Thai) counts as heard when it is not a substring of the main text; any other word
    when it is not one of the main text's words."""
    second = transcript.get("second") or {}
    if not second.get("segments"):
        return ""
    main_text = clip_text(transcript, start, end)
    main_words = {normalise(w) for w in main_text.split()}
    main_flat = normalise(main_text)
    tokens: list[str] = []
    for seg in second["segments"]:
        if seg["end"] < start or seg["start"] > end:
            continue
        words = seg.get("words") or []
        if words:
            tokens.extend(w["word"] for w in words if start <= (w["start"] + w["end"]) / 2 <= end)
        elif start <= (seg["start"] + seg["end"]) / 2 <= end:
            tokens.extend(seg["text"].split())
    out, seen = [], set()
    for tok in tokens:
        n = normalise(tok)
        if not n or n in seen:
            continue
        present = n in main_flat if _UNSPACED.search(n) else n in main_words
        if not present:
            seen.add(n)
            out.append(re.sub(r"^\W+|\W+$", "", tok.strip()))
    return " ".join(out)


def clip_text(transcript: dict, start: float, end: float) -> str:
    """Transcript words whose midpoint falls inside [start, end]."""
    out = []
    for seg in transcript.get("segments") or []:
        if seg["end"] < start or seg["start"] > end:
            continue
        words = seg.get("words") or []
        if words:
            out.extend(w["word"] for w in words if start <= (w["start"] + w["end"]) / 2 <= end)
        elif start <= (seg["start"] + seg["end"]) / 2 <= end:
            out.append(" " + seg["text"])
    return "".join(out).strip()


def translate(model: Any, audio: np.ndarray, language: str) -> list[dict]:
    """Whisper's `translate` task: English text for speech in `language` (a Whisper code).

    The language is forced to the one found at transcription. Returns segments
    `{start, end, text}`; stock-phrase segments (hallucinations on silence or music) are kept
    here and dropped by `translated_clips`.
    """
    segs, _info = model.transcribe(
        audio, task="translate", language=language, beam_size=5, vad_filter=False,
        condition_on_previous_text=False)
    return [{"start": round(s.start, 3), "end": round(s.end, 3), "text": s.text.strip()}
            for s in segs]


def translated_clips(segments: list[dict], clips: list[tuple[int, float, float]]) -> dict[int, str]:
    """English text per clip index: each non-stock segment goes to the clip holding its midpoint."""
    kept = {"segments": [s for s in segments if not is_stock_phrase(s["text"])]}
    return {idx: clip_text(kept, start, end) for idx, start, end in clips}
