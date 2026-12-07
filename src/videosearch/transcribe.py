"""Speech-to-text and spoken-language ID with faster-whisper.

- Audio is decoded by FFmpeg to 16 kHz mono and passed to Whisper as a NumPy
  array. There is no VAD filter: it drops sung vocals and short exclamations.
- Without VAD, Whisper invents stock phrases ("Thank you.") on silence, music
  and noise, but then reports a low language probability. The hallucination
  guard discards a transcript when the language probability is below
  `MIN_LANG_PROB`, or when every segment is a known stock phrase. The
  language is then stored as "unknown".
"""

from __future__ import annotations

import logging
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

MODEL = "large-v3-turbo"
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
    "subtitles by the amaraorg community",
    "ご視聴ありがとうございました",
    "字幕by索兰娅",
    "谢谢观看",
    "продолжение следует",
}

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


def hallucination_reason(segments: list[dict], language_prob: float) -> str | None:
    """Why a transcript should be discarded, or None to keep it."""
    if not segments:
        return None
    if language_prob < MIN_LANG_PROB:
        return f"language probability {language_prob:.2f} < {MIN_LANG_PROB}"
    if all(normalise(s["text"]) in _STOCK or not normalise(s["text"]) for s in segments):
        return "stock phrase only"
    return None


def transcribe(model: Any, audio: np.ndarray) -> dict:
    """Run Whisper and return the `transcript.json` content."""
    if audio.size < SAMPLE_RATE // 10:  # under 0.1 s of audio: nothing to transcribe
        return {"language": UNKNOWN, "language_prob": 0.0, "segments": [], "discarded": None}

    segs, info = model.transcribe(
        audio,
        beam_size=5,
        vad_filter=False,
        condition_on_previous_text=False,
        word_timestamps=True,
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
        for s in segs
    ]
    result = {
        "language": info.language,
        "language_prob": round(float(info.language_probability), 3),
        "segments": segments,
        "discarded": None,
    }
    reason = hallucination_reason(segments, info.language_probability)
    if reason:
        result["discarded"] = {"reason": reason, "text": " ".join(s["text"] for s in segments)}
        result["segments"] = []
        result["language"] = UNKNOWN
    elif not segments:
        result["language"] = UNKNOWN
    return result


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
