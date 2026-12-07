"""On-screen text (OCR) and text language ID.

- Keyframes: `MIN_FRAMES`–`MAX_FRAMES` evenly spaced frames per clip, decoded
  by FFmpeg. A frame that looks the same as the previous one reuses its result.
- OCR: RapidOCR with the PP-OCRv6 small detection and recognition models on
  CPU. Boxes are detected once per frame, then read in one batch. The default recognition model reads Chinese, Japanese and Latin-script
  languages. Text in other scripts (Cyrillic, Arabic, Korean, Devanagari,
  Thai, Greek, ...) is still detected, but is read as empty text or as
  Latin-looking junk with a lower score.
- Per-script re-run: a text box whose reading is unsure (score below
  `UNSURE_SCORE`, or far fewer characters than the box width suggests) is read
  again with each script model. A script model's reading replaces the default
  only if it is mostly letters of that script and scores clearly higher.
  In the first `MAX_SCANS` frames of a file that have unsure boxes, every
  script model is tried; later frames only try the scripts already found.
- Text language: lingua on the file's deduplicated text, after removing
  handles, URLs and platform names (watermarks). A language is stored only
  when there is enough text and lingua is confident; otherwise "unknown".
  Han, kana and Hangul characters count as several letters toward "enough".
"""

from __future__ import annotations

import difflib
import math
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import frames

UNKNOWN = "unknown"
MODEL = "PP-OCRv6 small"
DEFAULT_SCRIPT = "default"

# Keyframes per clip: one per FRAME_EVERY seconds, within [MIN_FRAMES, MAX_FRAMES].
MIN_FRAMES = 2
MAX_FRAMES = 4
FRAME_EVERY = 12.0
FRAME_MAX_SIDE = 1280      # downscale larger frames; text boxes are read at this size
DET_MAX_SIDE = 960         # text detection runs at most at this size
OCR_THREADS = 4            # per model; every core per model made reads slower and erratic
SAME_FRAME_DIFF = 2.0      # mean abs difference (0-255) on a 32x32 grey thumbnail

MIN_SCORE = 0.5            # drop readings below this ...
MIN_LETTERS = 2            # ... or with fewer letters/digits than this
UNSURE_SCORE = 0.9         # below this, try the other script models
MIN_FILL = 0.5             # expected characters per box: box width / height * MIN_FILL
REPLACE_MARGIN = 0.1       # a script model must beat the default reading by this much
MIN_SCRIPT_SHARE = 0.5     # ... and at least this share of its letters must be in its script
MAX_SCANS = 3              # frames per file whose unsure boxes try every script model

MIN_LANG_LETTERS = 20      # text language needs at least this many letters ...
WIDE_CHAR_LETTERS = 3      # (a Han, kana or Hangul character counts as this many)
MIN_LANG_CONF = 0.5        # ... and at least this lingua confidence
DEDUPE_RATIO = 0.85        # lines at least this similar count as the same line

# Script models: RapidOCR language name -> (PP-OCR version, Unicode name prefix).
SCRIPTS: dict[str, tuple[str, str]] = {
    "cyrillic": ("PP-OCRv5", "CYRILLIC"),
    "arabic": ("PP-OCRv5", "ARABIC"),
    "korean": ("PP-OCRv5", "HANGUL"),
    "devanagari": ("PP-OCRv5", "DEVANAGARI"),
    "th": ("PP-OCRv5", "THAI"),
    "el": ("PP-OCRv5", "GREEK"),
    "ta": ("PP-OCRv5", "TAMIL"),
    "te": ("PP-OCRv5", "TELUGU"),
    "ka": ("PP-OCRv4", "GEORGIAN"),
}

_HANDLE = re.compile(r"@[\w.]+")
_URL = re.compile(r"https?://\S+|www\.\S+|\b[\w-]+\.(?:com|net|org|tv|io|me|gg|co)\b", re.I)
_PLATFORMS = re.compile(
    r"\b(?:tiktok|instagram|youtube|youtu\.be|facebook|twitter|snapchat|reddit|twitch|"
    r"kwai|likee|douyin)\b", re.I)
_NON_WORD = re.compile(r"[\W_]+")


@dataclass
class Line:
    text: str
    score: float
    box: list[list[int]]
    script: str = DEFAULT_SCRIPT


# --------------------------------------------------------------------------- frames

def keyframe_times(start: float, end: float) -> list[float]:
    length = max(end - start, 0.0)
    n = min(MAX_FRAMES, max(MIN_FRAMES, math.ceil(length / FRAME_EVERY)))
    return [round(start + (i + 0.5) * length / n, 3) for i in range(n)]


def extract_frame(path: Path, t: float) -> np.ndarray | None:
    """Decode one frame at `t` seconds as a BGR array (None past the last frame)."""
    return frames.extract_frame(path, t, FRAME_MAX_SIDE)


def same_frame(a: np.ndarray, b: np.ndarray) -> bool:
    import cv2

    def thumb(img):
        return cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (32, 32),
                          interpolation=cv2.INTER_AREA).astype(np.float32)

    return float(np.abs(thumb(a) - thumb(b)).mean()) < SAME_FRAME_DIFF


# --------------------------------------------------------------------------- reading

def _letters(text: str) -> int:
    return sum(ch.isalnum() for ch in text)


def script_share(text: str, prefix: str) -> float:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    return sum(unicodedata.name(ch, "").startswith(prefix) for ch in letters) / len(letters)


def quality(text: str, score: float, ratio: float) -> float:
    """Score scaled down when the text is much shorter than the box suggests."""
    expected = max(1.0, MIN_FILL * ratio)
    return score * min(1.0, _letters(text) / expected)


def _engine(script: str | None = None):
    from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

    params: dict[str, Any] = {
        "Global.log_level": "error",
        "Global.use_cls": False,
        "Det.ocr_version": OCRVersion.PPOCRV6, "Det.model_type": ModelType.SMALL,
        "Det.limit_type": "max", "Det.limit_side_len": DET_MAX_SIDE,
        "Rec.ocr_version": OCRVersion.PPOCRV6, "Rec.model_type": ModelType.SMALL,
        "EngineConfig.onnxruntime.intra_op_num_threads": OCR_THREADS,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
    }
    if script is not None:
        version = SCRIPTS[script][0]
        params.update({"Rec.ocr_version": OCRVersion(version), "Rec.model_type": ModelType.MOBILE,
                       "Rec.lang_type": LangRec(script)})
    return RapidOCR(params=params)


def _recognise(engine, crops: list[np.ndarray]) -> list[tuple[str, float]]:
    """Read a batch of text-box crops; empty readings are kept (as "", 0.0)."""
    # recognize_txt() is RapidOCR's batch step; its public call drops empty readings,
    # which are exactly the boxes that need another script model.
    r = engine.recognize_txt(crops)
    return [(t, float(s)) for t, s in zip(r.txts, r.scores)]


class Reader:
    """Detects text boxes and reads them, re-reading unsure boxes per script."""

    def __init__(self):
        self.engine = _engine()
        self._script_engines: dict[str, Any] = {}
        self.start_file()

    def start_file(self) -> None:
        self.found: list[str] = []  # scripts found in this file
        self.scans = 0              # frames that tried every script

    def _script_engine(self, script: str):
        if script not in self._script_engines:
            self._script_engines[script] = _engine(script)
        return self._script_engines[script]

    def _scripts_to_try(self) -> list[str]:
        if self.scans < MAX_SCANS:
            self.scans += 1
            return self.found + [s for s in SCRIPTS if s not in self.found]
        return list(self.found)

    def detect(self, img: np.ndarray) -> list[np.ndarray]:
        # RapidOCR keeps call flags between calls, so pass all of them every time.
        det = self.engine(img, use_det=True, use_cls=False, use_rec=False)
        return list(det.boxes) if det.boxes is not None else []

    def read(self, img: np.ndarray) -> list[Line]:
        h_img, w_img = img.shape[:2]
        boxes, crops, ratios = [], [], []
        for box in self.detect(img):
            x0, y0 = np.floor(box.min(0)).astype(int)
            x1, y1 = np.ceil(box.max(0)).astype(int)
            crop = img[max(0, y0 - 2):min(h_img, y1 + 2), max(0, x0 - 2):min(w_img, x1 + 2)]
            if crop.size == 0:
                continue
            boxes.append(box)
            crops.append(crop)
            ratios.append((x1 - x0) / max(1, y1 - y0))
        if not crops:
            return []

        readings = [(t, s, DEFAULT_SCRIPT) for t, s in _recognise(self.engine, crops)]
        quals = [quality(t, s, r) for (t, s, _), r in zip(readings, ratios)]
        unsure = [i for i, ((_, s, _), q) in enumerate(zip(readings, quals))
                  if s < UNSURE_SCORE or q < s]
        if unsure:
            default_quals = list(quals)
            for script in self._scripts_to_try():
                alt = _recognise(self._script_engine(script), [crops[i] for i in unsure])
                for i, (text, score) in zip(unsure, alt):
                    if script_share(text, SCRIPTS[script][1]) < MIN_SCRIPT_SHARE:
                        continue
                    q = quality(text, score, ratios[i])
                    if q >= default_quals[i] + REPLACE_MARGIN and q > quals[i]:
                        readings[i], quals[i] = (text, score, script), q
                        if script not in self.found:
                            self.found.append(script)

        lines = []
        for box, (text, score, script) in zip(boxes, readings):
            text = " ".join(text.split())
            if score < MIN_SCORE or _letters(text) < MIN_LETTERS:
                continue
            lines.append(Line(text, round(score, 3), box.round().astype(int).tolist(), script))
        return lines


# --------------------------------------------------------------------------- text

def _key(text: str) -> str:
    return _NON_WORD.sub("", text.casefold())


def dedupe(lines: list[Line]) -> list[Line]:
    """Drop repeated lines (same text or near-identical readings), keeping first-seen order.

    A partial reading inside a longer one is dropped; of two similar readings
    the higher-scoring one is kept.
    """
    kept: list[Line] = []
    keys: list[str] = []
    for line in lines:
        k = _key(line.text)
        if not k:
            continue
        for i, kk in enumerate(keys):
            if k == kk or k in kk:
                break
            if kk in k or difflib.SequenceMatcher(None, k, kk).ratio() >= DEDUPE_RATIO:
                if kk in k or line.score > kept[i].score:
                    kept[i], keys[i] = line, k
                break
        else:
            kept.append(line)
            keys.append(k)
    return kept


def strip_watermarks(text: str) -> str:
    """Remove handles, URLs and platform names, which mislead language ID."""
    for pattern in (_URL, _HANDLE, _PLATFORMS):
        text = pattern.sub(" ", text)
    return " ".join(text.split())


_detector = None


def _language_detector():
    global _detector
    if _detector is None:
        from lingua import LanguageDetectorBuilder

        _detector = LanguageDetectorBuilder.from_all_languages().build()
    return _detector


def _lang_weight(ch: str) -> int:
    """Han, kana and Hangul pack about a word into a character: weigh them up."""
    o = ord(ch)
    wide = (0x3040 <= o <= 0x30FF or 0x3400 <= o <= 0x9FFF or 0xAC00 <= o <= 0xD7A3
            or 0x1100 <= o <= 0x11FF or 0xF900 <= o <= 0xFAFF)
    return WIDE_CHAR_LETTERS if wide else 1


def text_language(texts: list[str]) -> dict[str, Any]:
    """Language of on-screen text: {language, prob, letters}; "unknown" below the floors.

    `letters` is weighted: a Han, kana or Hangul character counts as several.
    """
    parts = [strip_watermarks(t) for t in texts]
    text = "\n".join(p for p in parts if _letters(p) >= 3)
    letters = sum(_lang_weight(ch) for ch in text if ch.isalpha())
    result = {"language": UNKNOWN, "prob": 0.0, "letters": letters}
    if letters < MIN_LANG_LETTERS:
        return result
    values = _language_detector().compute_language_confidence_values(text)
    if values:
        top = values[0]
        result["prob"] = round(top.value, 3)
        if top.value >= MIN_LANG_CONF:
            result["language"] = top.language.iso_code_639_1.name.lower()
    return result


# --------------------------------------------------------------------------- whole file

def ocr_video(reader: Reader, path: Path, clips: list[tuple[int, float, float]]) -> dict[str, Any]:
    """OCR the keyframes of each clip.

    `clips` is a list of (idx, start, end). Returns the `ocr.json` content:
    frames with their lines, per-clip text, scripts used and text language.
    """
    reader.start_file()
    frame_log: list[dict[str, Any]] = []
    clip_text: dict[int, str] = {}
    all_lines: list[Line] = []
    prev_img = prev_lines = None
    prev_index = None
    for idx, start, end in clips:
        lines_in_clip: list[Line] = []
        for t in keyframe_times(start, end):
            img = extract_frame(path, t)
            if img is None:
                continue
            if prev_img is not None and same_frame(prev_img, img):
                lines, same_as = prev_lines, prev_index
            else:
                lines, same_as = reader.read(img), None
                prev_img, prev_lines, prev_index = img, lines, len(frame_log)
            frame_log.append({"t": t, "clip": idx, "same_as": same_as,
                           "lines": [asdict(l) for l in lines] if same_as is None else []})
            lines_in_clip += lines
        clip_lines = dedupe(lines_in_clip)
        clip_text[idx] = "\n".join(l.text for l in clip_lines)
        all_lines += clip_lines
    texts = [l.text for l in dedupe(all_lines)]
    lang = text_language(texts)
    scripts = sorted({l.script for l in all_lines} - {DEFAULT_SCRIPT})
    return {
        "model": MODEL,
        "frames": frame_log,
        "clip_text": {str(k): v for k, v in clip_text.items()},
        "scripts": scripts,
        "language": lang["language"],
        "language_prob": lang["prob"],
        "language_letters": lang["letters"],
    }
