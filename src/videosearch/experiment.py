"""Experiments: richer captions and embeddings that carry how a clip sounds.

Nothing here touches the default pipeline. Everything is written next to the sidecars in
`sidecars/<sha>/exp/`, so it can be deleted without harm:

* `caption2.json`: a second caption per clip. The captioner sees the same 8 frames as the
  normal caption plus, in the prompt, the clip's transcript (with its language name), the
  on-screen text and the audio notes (`audio.json`). `captions.json` and `clips.caption`
  are never written.
* `<variant>.npy` / `<variant>.json`: one vector per clip (float16, row = clip index) from
  the same frames as the normal embedding and a different text part (see `variant_text`),
  plus the text each clip was given.

Variants:

* `audio`: `Speech (<Language>): ...`, `On-screen text: ...`, `Audio: <notes>`.
* `rich`:  `Description: <caption2>`, `Audio: <notes>`, `Speech (<Language>): ...`,
  `On-screen text: ...`.

`matrix_loader(name)` gives the eval harness a clip-vector matrix in the searcher's row order.
Each command loads one model, runs over the library and unloads it.
"""

from __future__ import annotations

import gc
import logging
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import audio, caption, embed
from .config import Config, ConfigError
from .fsutil import read_json, write_json
from .ingest import StopSignal, _free_gpu

log = logging.getLogger(__name__)

EXP_DIR = "exp"
VARIANTS = ("audio", "rich")
CAPTION2_VERSION = "1"
CAPTION2_MAX_NEW_TOKENS = 160
TRANSCRIPT_MAX_CHARS = 700      # of the transcript given to the captioner
OCR_MAX_CHARS = 300
TEXT_FORMAT = "exp-text:v1"     # bump when `variant_text` changes

CAPTION2_PROMPT = (
    "Describe what happens in this video clip in 2-3 sentences for a search index: the people "
    "or objects and their actions, what is being said (give the gist in English if the speech is "
    "in another language), and the mood and energy. Only state what is supported by the frames, "
    "the transcript, the on-screen text or the audio notes. Do not invent names, places or events."
)


class ExperimentError(ConfigError):
    """A prerequisite of an experiment is missing."""


def exp_dir(sidecars: Path, sha: str) -> Path:
    return sidecars / sha / EXP_DIR


# --------------------------------------------------------------------------- text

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


def caption2_prompt(transcript: str | None, language: str | None, ocr_text: str | None,
                    notes: str | None) -> str:
    """The captioner's text prompt: what is known besides the frames, then the instruction."""
    lines = []
    speech = shorten(transcript, TRANSCRIPT_MAX_CHARS)
    if speech:
        lines.append(f"Transcript ({language}): {speech}" if language else f"Transcript: {speech}")
    on_screen = shorten(ocr_text, OCR_MAX_CHARS)
    if on_screen:
        lines.append(f"On-screen text: {on_screen}")
    if notes:
        lines.append(f"Audio notes: {notes}")
    context = "\n".join(lines) if lines else "No transcript, on-screen text or audio notes."
    return f"Known about this clip besides the frames:\n{context}\n\n{CAPTION2_PROMPT}"


def variant_text(variant: str, transcript: str | None, ocr_text: str | None, language: str | None,
                 notes: str | None, caption2: str | None) -> str:
    """The text part of a clip's embedding input for an experimental variant."""
    speech = None
    if transcript and transcript.strip():
        speech = f"Speech ({language}): {transcript.strip()}" if language \
            else f"Speech: {transcript.strip()}"
    on_screen = f"On-screen text: {ocr_text.strip()}" if ocr_text and ocr_text.strip() else None
    audio_line = f"Audio: {notes.strip()}" if notes and notes.strip() else None
    if variant == "audio":
        parts = [speech, on_screen, audio_line]
    elif variant == "rich":
        desc = f"Description: {caption2.strip()}" if caption2 and caption2.strip() else None
        parts = [desc, audio_line, speech, on_screen]
    else:
        raise ValueError(f"unknown variant {variant!r} (available: {', '.join(VARIANTS)})")
    return "\n".join(p for p in parts if p)


# --------------------------------------------------------------------------- sidecars

def load_notes(sidecars: Path, sha: str) -> dict[int, str]:
    """Audio notes per clip index from `audio.json` ({} when the file is missing)."""
    path = sidecars / sha / "audio.json"
    if not path.exists():
        return {}
    return {int(i): c.get("notes") or "" for i, c in read_json(path).get("clips", {}).items()}


def load_caption2(sidecars: Path, sha: str) -> dict[int, str]:
    path = exp_dir(sidecars, sha) / "caption2.json"
    if not path.exists():
        return {}
    return {int(i): t for i, t in read_json(path).get("clips", {}).items()}


@dataclass
class ExpResult:
    done: int = 0
    skipped: int = 0         # output already there
    failed: int = 0
    missing: int = 0         # library file not found
    left_for_next_run: int = 0
    clips: int = 0
    seconds: float = 0.0     # model loading excluded
    load_seconds: float = 0.0
    peak_vram_mb: float | None = None
    stopped: str | None = None
    failures: list[str] = field(default_factory=list)


def _videos(con: sqlite3.Connection) -> list[sqlite3.Row]:
    return con.execute(
        "SELECT id, path, sha256, fps, speech_lang FROM videos "
        "WHERE status='done' AND duplicate_of IS NULL ORDER BY id").fetchall()


def _clip_rows(con: sqlite3.Connection, video_id: int) -> list[sqlite3.Row]:
    return con.execute("SELECT idx, start_s, end_s, transcript, ocr_text FROM clips "
                       "WHERE video_id=? ORDER BY idx", (video_id,)).fetchall()


def _peak_vram() -> float | None:
    try:
        import torch

        return torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else None
    except ImportError:
        return None


def _run(con: sqlite3.Connection, stop: StopSignal, limit: int | None, force: bool,
         is_fresh: Callable[[sqlite3.Row, list[sqlite3.Row]], bool],
         load: Callable[[], object],
         process: Callable[[object, sqlite3.Row, list[sqlite3.Row]], int]) -> ExpResult:
    """Shared loop: pick the videos that need work, load the model once, process each video."""
    result = ExpResult()
    todo = []
    for v in _videos(con):
        clips = _clip_rows(con, v["id"])
        if not Path(v["path"]).exists():
            log.warning("missing from the library: %s", v["path"])
            result.missing += 1
        elif not force and is_fresh(v, clips):
            result.skipped += 1
        else:
            todo.append((v, clips))
    if limit:
        result.left_for_next_run = max(0, len(todo) - limit)
        todo = todo[:limit]
    if not todo:
        return result
    t0 = time.time()
    model = load()
    result.load_seconds = time.time() - t0
    try:
        t0 = time.time()
        for i, (v, clips) in enumerate(todo):
            result.stopped = result.stopped or stop.reason()
            if result.stopped:
                result.left_for_next_run += len(todo) - i
                break
            try:
                result.clips += process(model, v, clips)
                result.done += 1
            except Exception as e:
                log.error("failed for %s: %s: %s", Path(v["path"]).name, type(e).__name__, e)
                result.failed += 1
                result.failures.append(Path(v["path"]).name)
        result.seconds = time.time() - t0
    finally:
        model = None   # drop the model before freeing the GPU cache
        gc.collect()
        _free_gpu()
    result.peak_vram_mb = _peak_vram()
    return result


# --------------------------------------------------------------------------- caption2

def run_caption2(cfg: Config, con: sqlite3.Connection, stop: StopSignal | None = None,
                 limit: int | None = None, force: bool = False, model_factory=None) -> ExpResult:
    """Write `exp/caption2.json` for every library video that lacks it."""
    sidecars = cfg.folders.sidecars

    def is_fresh(v, clips):
        path = exp_dir(sidecars, v["sha256"]) / "caption2.json"
        if not path.exists():
            return False
        data = read_json(path)
        return data.get("version") == CAPTION2_VERSION and \
            set(data.get("clips", {})) == {str(c["idx"]) for c in clips}

    def process(captioner, v, clips):
        notes = load_notes(sidecars, v["sha256"])
        language = audio.language_name(v["speech_lang"])
        out, prompts = {}, {}
        for c in clips:
            prompt = caption2_prompt(c["transcript"], language, c["ocr_text"], notes.get(c["idx"]))
            out[str(c["idx"])] = caption.caption_clip(
                captioner, Path(v["path"]), c["start_s"], c["end_s"], prompt=prompt,
                max_new_tokens=CAPTION2_MAX_NEW_TOKENS)
            prompts[str(c["idx"])] = prompt
        write_json(exp_dir(sidecars, v["sha256"]) / "caption2.json", {
            "version": CAPTION2_VERSION, "model": caption.MODEL, "frames": caption.FRAMES,
            "frame_max_side": caption.FRAME_MAX_SIDE, "max_new_tokens": CAPTION2_MAX_NEW_TOKENS,
            "instruction": CAPTION2_PROMPT, "clips": out, "prompts": prompts,
        })
        return len(clips)

    return _run(con, stop or StopSignal(), limit, force, is_fresh,
                lambda: (model_factory or caption.load_model)(), process)


# --------------------------------------------------------------------------- embeddings

def run_embed(cfg: Config, con: sqlite3.Connection, variant: str, stop: StopSignal | None = None,
              limit: int | None = None, force: bool = False, model_factory=None) -> ExpResult:
    """Write `exp/<variant>.npy` and `.json` for every library video that lacks them."""
    if variant not in VARIANTS:
        raise ExperimentError(f"unknown variant {variant!r} (available: {', '.join(VARIANTS)})")
    sidecars = cfg.folders.sidecars

    def is_fresh(v, clips):
        d = exp_dir(sidecars, v["sha256"])
        if not (d / f"{variant}.npy").exists() or not (d / f"{variant}.json").exists():
            return False
        info = read_json(d / f"{variant}.json")
        return info.get("text_format") == TEXT_FORMAT and \
            info.get("settings_hash") == embed.settings_hash() and \
            set(info.get("clips", {})) == {str(c["idx"]) for c in clips}

    def process(embedder, v, clips):
        notes = load_notes(sidecars, v["sha256"])
        captions = load_caption2(sidecars, v["sha256"]) if variant == "rich" else {}
        if not notes:
            raise ExperimentError("no audio.json (run `videosearch audio` first)")
        if variant == "rich" and not captions:
            raise ExperimentError("no caption2 (run `videosearch experiment caption2` first)")
        language = audio.language_name(v["speech_lang"])
        vectors, info = [], {}
        for c in clips:
            text = variant_text(variant, c["transcript"], c["ocr_text"], language,
                                notes.get(c["idx"]), captions.get(c["idx"]))
            vec, n, shortened = embed.embed_clip(
                embedder, Path(v["path"]), c["start_s"], c["end_s"], v["fps"], text)
            vectors.append(vec)
            info[str(c["idx"])] = {"frames": n, "text_shortened": shortened, "text": text}
        d = exp_dir(sidecars, v["sha256"])
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / f"{variant}.npy", np.stack(vectors).astype(np.float16))
        write_json(d / f"{variant}.json", {
            "variant": variant, "text_format": TEXT_FORMAT, "model": embed.MODEL,
            "revision": getattr(embedder, "revision", None), "dims": embed.DIMS,
            "settings": embed.settings(), "settings_hash": embed.settings_hash(), "clips": info,
        })
        return len(clips)

    return _run(con, stop or StopSignal(), limit, force, is_fresh,
                lambda: (model_factory or embed.load_model)(), process)


# --------------------------------------------------------------------------- eval hook

def load_matrix(con: sqlite3.Connection, sidecars: Path, clip_ids, variant: str) -> np.ndarray:
    """Experimental vectors for `clip_ids` (database clip ids), in that order, float16.

    Raises `ExperimentError` when any clip has no vector, so a comparison never silently
    mixes experimental and normal vectors."""
    rows = {r["id"]: (r["sha256"], r["idx"]) for r in con.execute(
        "SELECT c.id, c.idx, v.sha256 FROM clips c JOIN videos v ON v.id=c.video_id")}
    cache: dict[str, np.ndarray | None] = {}
    out = np.zeros((len(clip_ids), embed.DIMS), dtype=np.float16)
    missing = 0
    for i, cid in enumerate(clip_ids):
        sha, idx = rows[int(cid)]
        if sha not in cache:
            npy = exp_dir(sidecars, sha) / f"{variant}.npy"
            cache[sha] = np.load(npy) if npy.exists() else None
        arr = cache[sha]
        if arr is None or idx >= len(arr):
            missing += 1
        else:
            out[i] = arr[idx]
    if missing:
        raise ExperimentError(
            f"variant {variant!r}: no vectors for {missing} of {len(clip_ids)} clip(s); run "
            f"`videosearch experiment embed --name {variant}`")
    return out


def matrix_loader(variant: str) -> Callable:
    """`Variant.matrix` hook: the experimental matrix in the searcher's row order."""
    def load(searcher) -> np.ndarray:
        if searcher.sidecars is None:
            raise ExperimentError("the searcher has no sidecars folder")
        con, own = searcher._connect()
        try:
            return load_matrix(con, searcher.sidecars, searcher._ids, variant)
        finally:
            if own:
                con.close()
    return load
