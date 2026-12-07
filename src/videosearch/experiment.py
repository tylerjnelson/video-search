"""Experiments: richer captions and embeddings that carry how a clip sounds.

Nothing here touches the default pipeline. Everything is written next to the sidecars in
`sidecars/<sha>/exp/`, so it can be deleted without harm:

* `caption2.json`: a second caption per clip. The captioner sees the same 8 frames as the
  normal caption plus, in the prompt, the clip's transcript (with its language name), the
  on-screen text and the audio notes (`audio.json`) as short facts (`caption.rich_prompt`);
  the output goes through `caption.clean_caption`. `captions.json` and `clips.caption`
  are never written.
* `caption_visual.json`: a visual-only caption (frames, no transcript or audio notes in the prompt).
* `speech_summary.json`: a text-only call to the same model, given the clip's transcript and its
  language name; skipped for clips without transcript. Sung vocals (audio notes) get a gist of
  the lyrics, marked as such.
* `speech_tr.json`: an English rendering (at most 2 sentences) of non-English speech only.
* `speech_wtr_<model>.json`: Whisper's own `translate` task (English text) for non-English speech,
  from `large-v3` (`speech_wtr_large-v3.json`) or `large-v3-turbo` (`speech_wtr_turbo.json`; that
  model was not trained to translate, so it is only a comparison). The whole audio track is
  translated and the segments are split into clips by midpoint; stock-phrase segments are dropped.
  Videos whose spoken language is English, unknown or without a transcript get empty clips and
  never load the audio or the model.
* `<variant>.npy` / `<variant>.json`: one vector per clip (float16, row = clip index) from
  the same frames as the normal embedding and a different text part (see `variant_text`),
  plus the text each clip was given.

Variants:

* `audio`: `Speech (<Language>): ...`, `On-screen text: ...`, `Audio: <notes>`.
* `rich`:  `Description: <caption2>`, `Audio: <notes>`, `Speech (<Language>): ...`,
  `On-screen text: ...`.
* `composed`: `Description: <visual caption>`, `Speech summary: <summary>`, `Audio: <notes>`,
  `Speech (<Language>): ...`, `On-screen text: ...`; `composed_novis` is the same without the
  Description line; `composed_nosum` is `composed` without the Speech summary line (it needs only
  `caption_visual.json` and `audio.json`); since it was adopted, it is the text of the default
  pipeline (`embed.clip_text`), and the same text with the library's own captions is what `embed` writes; `composed_tr` replaces the summary by `Speech summary
  (English): ...` from `speech_tr.json` (non-English speech only); `composed_wtr` and
  `composed_wtr_turbo` are `composed_nosum` plus a line `Speech (English translation): ...` right
  after the `Speech (<Language>)` line, from the two Whisper translations above.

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

from . import audio, caption, embed, transcribe
from .config import Config, ConfigError
from .fsutil import read_json, write_json
from .ingest import StopSignal, _free_gpu

log = logging.getLogger(__name__)

EXP_DIR = "exp"
VARIANTS = ("audio", "rich", "composed", "composed_novis", "composed_nosum", "composed_tr",
            "composed_wtr", "composed_wtr_turbo")
CAPTION2_VERSION = "2"          # 2: tightened prompt (caption.RICH_INSTRUCTION) and post-check
CAPTION2_MAX_NEW_TOKENS = caption.RICH_MAX_NEW_TOKENS
WTR_MODELS = {"large-v3": "large-v3", "large-v3-turbo": "turbo"}      # Whisper model -> file tag
WTR_FILES = {"composed_wtr": "speech_wtr_large-v3.json", "composed_wtr_turbo": "speech_wtr_turbo.json"}
TEXT_FORMAT = "exp-text:v1"     # bump when `variant_text` changes


class ExperimentError(ConfigError):
    """A prerequisite of an experiment is missing."""


def exp_dir(sidecars: Path, sha: str) -> Path:
    return sidecars / sha / EXP_DIR


# --------------------------------------------------------------------------- text

def caption2_prompt(transcript, language, ocr_text, notes) -> str:
    return caption.rich_prompt(transcript, language, ocr_text, notes)


def variant_text(variant: str, transcript: str | None, ocr_text: str | None, language: str | None,
                 notes: str | None, caption2: str | None, visual: str | None = None,
                 summary: str | None = None, wtr: str | None = None) -> str:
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
    elif variant == "composed_tr":
        desc = f"Description: {visual.strip()}" if visual and visual.strip() else None
        gist = f"Speech summary (English): {summary.strip()}" if summary and summary.strip() else None
        parts = [desc, gist, audio_line, speech, on_screen]
    elif variant in WTR_FILES:
        desc = f"Description: {visual.strip()}" if visual and visual.strip() else None
        english = f"Speech (English translation): {wtr.strip()}" if wtr and wtr.strip() else None
        parts = [desc, audio_line, speech, english if speech else None, on_screen]
    elif variant == "composed_nosum":      # what the default pipeline embeds
        return embed.clip_text(visual, notes, transcript, language, ocr_text)
    elif variant in ("composed", "composed_novis"):
        desc = f"Description: {visual.strip()}" if visual and visual.strip() \
            and variant != "composed_novis" else None
        gist = f"Speech summary: {summary.strip()}" if summary and summary.strip() else None
        parts = [desc, gist, audio_line, speech, on_screen]
    else:
        raise ValueError(f"unknown variant {variant!r} (available: {', '.join(VARIANTS)})")
    return "\n".join(p for p in parts if p)


# --------------------------------------------------------------------------- sidecars

def load_notes(sidecars: Path, sha: str) -> dict[int, str]:
    """Audio notes per clip index from `audio.json` ({} when the file is missing)."""
    return audio.load_notes(sidecars / sha)


def load_caption2(sidecars: Path, sha: str) -> dict[int, str]:
    path = exp_dir(sidecars, sha) / "caption2.json"
    if not path.exists():
        return {}
    return {int(i): t for i, t in read_json(path).get("clips", {}).items()}


def _load_clips(sidecars: Path, sha: str, name: str) -> dict[int, str]:
    path = exp_dir(sidecars, sha) / name
    if not path.exists():
        return {}
    return {int(i): t for i, t in read_json(path).get("clips", {}).items()}


def load_visual(sidecars: Path, sha: str) -> dict[int, str]:
    return _load_clips(sidecars, sha, "caption_visual.json")


def load_summary(sidecars: Path, sha: str) -> dict[int, str]:
    """Speech summaries per clip index (clips without one are absent)."""
    return _load_clips(sidecars, sha, "speech_summary.json")


def load_summary_tr(sidecars: Path, sha: str) -> dict[int, str]:
    """English renderings of non-English speech per clip index (others are empty or absent)."""
    return _load_clips(sidecars, sha, "speech_tr.json")


def load_wtr(sidecars: Path, sha: str, variant: str) -> dict[int, str]:
    """Whisper English translations per clip index for a `composed_wtr*` variant."""
    return _load_clips(sidecars, sha, WTR_FILES[variant])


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
        out, prompts, raw, dropped = {}, {}, {}, {}
        for c in clips:
            note = notes.get(c["idx"])
            prompt = caption2_prompt(c["transcript"], language, c["ocr_text"], note)
            text = caption.caption_clip(
                captioner, Path(v["path"]), c["start_s"], c["end_s"], prompt=prompt,
                max_new_tokens=CAPTION2_MAX_NEW_TOKENS)
            out[str(c["idx"])], removed = caption.clean_caption(
                text, note, f"{c['transcript'] or ''} {c['ocr_text'] or ''}")
            prompts[str(c["idx"])] = prompt
            if removed:
                raw[str(c["idx"])], dropped[str(c["idx"])] = text, removed
        write_json(exp_dir(sidecars, v["sha256"]) / "caption2.json", {
            "version": CAPTION2_VERSION, "model": caption.MODEL, "frames": caption.FRAMES,
            "frame_max_side": caption.FRAME_MAX_SIDE, "max_new_tokens": CAPTION2_MAX_NEW_TOKENS,
            "instruction": caption.RICH_INSTRUCTION, "clips": out, "prompts": prompts,
            "uncleaned": raw, "dropped": dropped,
        })
        return len(clips)

    return _run(con, stop or StopSignal(), limit, force, is_fresh,
                lambda: (model_factory or caption.load_model)(), process)


# --------------------------------------------------------------------------- composed pieces

VISUAL_VERSION = "1"
SUMMARY_VERSION = "1"
TR_VERSION = "1"
WTR_VERSION = "1"


def _same_clips(data: dict, clips) -> bool:
    return set(data.get("clips", {})) == {str(c["idx"]) for c in clips}


def run_caption_visual(cfg: Config, con: sqlite3.Connection, stop: StopSignal | None = None,
                       limit: int | None = None, force: bool = False,
                       model_factory=None) -> ExpResult:
    """Write `exp/caption_visual.json`: a caption from the frames alone."""
    sidecars = cfg.folders.sidecars

    def is_fresh(v, clips):
        path = exp_dir(sidecars, v["sha256"]) / "caption_visual.json"
        if not path.exists():
            return False
        data = read_json(path)
        return data.get("version") == VISUAL_VERSION and _same_clips(data, clips)

    def process(captioner, v, clips):
        out, raw = {}, {}
        for c in clips:
            text = caption.caption_clip(
                captioner, Path(v["path"]), c["start_s"], c["end_s"], prompt=caption.VISUAL_PROMPT,
                max_new_tokens=caption.VISUAL_MAX_NEW_TOKENS)
            out[str(c["idx"])] = caption.clean_visual(text)
            if out[str(c["idx"])] != text.strip():
                raw[str(c["idx"])] = text
        write_json(exp_dir(sidecars, v["sha256"]) / "caption_visual.json", {
            "version": VISUAL_VERSION, "model": caption.MODEL, "frames": caption.FRAMES,
            "frame_max_side": caption.FRAME_MAX_SIDE, "max_new_tokens": caption.VISUAL_MAX_NEW_TOKENS,
            "prompt": caption.VISUAL_PROMPT, "clips": out, "uncleaned": raw,
        })
        return len(clips)

    return _run(con, stop or StopSignal(), limit, force, is_fresh,
                lambda: (model_factory or caption.load_model)(), process)


def run_speech_summary(cfg: Config, con: sqlite3.Connection, stop: StopSignal | None = None,
                       limit: int | None = None, force: bool = False,
                       model_factory=None) -> ExpResult:
    """Write `exp/speech_summary.json`: a text-only summary of each clip's transcript.

    Clips without a transcript get no entry. Sung vocals (audio notes say "singing") are
    summarised with the lyrics prompt and the result is prefixed "Song lyrics in <Language>: "."""
    sidecars = cfg.folders.sidecars

    def is_fresh(v, clips):
        path = exp_dir(sidecars, v["sha256"]) / "speech_summary.json"
        if not path.exists():
            return False
        data = read_json(path)
        return data.get("version") == SUMMARY_VERSION and _same_clips(data, clips)

    def process(model, v, clips):
        notes = load_notes(sidecars, v["sha256"])
        language = audio.language_name(v["speech_lang"])
        out, prompts = {}, {}
        for c in clips:
            speech = (c["transcript"] or "").strip()
            if not speech:
                continue
            singing = caption.is_singing(notes.get(c["idx"]))
            prompt = caption.speech_prompt(speech, language, singing)
            text = " ".join(model.generate_text(prompt, caption.SPEECH_MAX_NEW_TOKENS).split())
            if singing and text:
                text = f"Song lyrics in {language or 'an unknown language'}: {text}"
            out[str(c["idx"])] = text
            prompts[str(c["idx"])] = prompt
        write_json(exp_dir(sidecars, v["sha256"]) / "speech_summary.json", {
            "version": SUMMARY_VERSION, "model": caption.MODEL,
            "max_new_tokens": caption.SPEECH_MAX_NEW_TOKENS,
            "transcript_max_chars": caption.SPEECH_TRANSCRIPT_MAX_CHARS,
            "clips": {str(c["idx"]): out.get(str(c["idx"]), "") for c in clips},
            "prompts": prompts,
        })
        return len(out)   # clips summarised (the others have no transcript)

    return _run(con, stop or StopSignal(), limit, force, is_fresh,
                lambda: (model_factory or caption.load_model)(), process)


def run_speech_tr(cfg: Config, con: sqlite3.Connection, stop: StopSignal | None = None,
                  limit: int | None = None, force: bool = False,
                  model_factory=None) -> ExpResult:
    """Write `exp/speech_tr.json`: a plain English rendering of non-English speech.

    Clips whose spoken language is English, unknown or missing, and clips without a transcript,
    get an empty entry. Sung vocals get the lyrics prompt and the prefix "Song lyrics in
    <Language>: ". Greedy, with a repetition penalty; the text is cut to 2 sentences."""
    sidecars = cfg.folders.sidecars

    def is_fresh(v, clips):
        path = exp_dir(sidecars, v["sha256"]) / "speech_tr.json"
        if not path.exists():
            return False
        data = read_json(path)
        return data.get("version") == TR_VERSION and _same_clips(data, clips)

    def process(model, v, clips):
        notes = load_notes(sidecars, v["sha256"])
        language = audio.language_name(v["speech_lang"])
        out, prompts, raw = {}, {}, {}
        for c in clips:
            speech = (c["transcript"] or "").strip()
            if not speech or language in (None, "English"):
                continue
            singing = caption.is_singing(notes.get(c["idx"]))
            prompt = caption.tr_prompt(speech, language, singing)
            reply = model.generate_text(prompt, caption.TR_MAX_NEW_TOKENS,
                                        repetition_penalty=caption.TR_REPETITION_PENALTY)
            text = caption.clean_translation(reply)
            if singing and text:
                text = f"Song lyrics in {language}: {text}"
            out[str(c["idx"])] = text
            prompts[str(c["idx"])] = prompt
            raw[str(c["idx"])] = reply
        write_json(exp_dir(sidecars, v["sha256"]) / "speech_tr.json", {
            "version": TR_VERSION, "model": caption.MODEL,
            "max_new_tokens": caption.TR_MAX_NEW_TOKENS,
            "repetition_penalty": caption.TR_REPETITION_PENALTY,
            "transcript_max_chars": caption.SPEECH_TRANSCRIPT_MAX_CHARS,
            "clips": {str(c["idx"]): out.get(str(c["idx"]), "") for c in clips},
            "prompts": prompts, "raw": raw,
        })
        return len(out)   # clips rendered (English, empty and unknown-language clips are skipped)

    return _run(con, stop or StopSignal(), limit, force, is_fresh,
                lambda: (model_factory or caption.load_model)(), process)


class _LazyWhisper:
    """Loads the Whisper model on first use, so a run that has nothing to translate never loads it."""

    def __init__(self, factory: Callable[[str], object], name: str):
        self._factory, self._name, self._model = factory, name, None

    def get(self):
        if self._model is None:
            self._model = self._factory(self._name)
        return self._model


def run_speech_wtr(cfg: Config, con: sqlite3.Connection, stop: StopSignal | None = None,
                   limit: int | None = None, force: bool = False, model_factory=None,
                   whisper_model: str = "large-v3") -> ExpResult:
    """Write `exp/speech_wtr_<model>.json`: Whisper's `translate` task for non-English speech.

    `model_factory(name)` loads the Whisper model (`transcribe.load_model` by default). Videos whose
    spoken language is English, unknown or missing, or that have no transcript, get empty clips
    without decoding audio or loading the model. Translated segments go to the clip that contains
    their midpoint; stock-phrase segments are dropped."""
    if whisper_model not in WTR_MODELS:
        raise ExperimentError(f"unknown Whisper model {whisper_model!r} "
                              f"(available: {', '.join(WTR_MODELS)})")
    sidecars = cfg.folders.sidecars
    fname = f"speech_wtr_{WTR_MODELS[whisper_model]}.json"

    def is_fresh(v, clips):
        path = exp_dir(sidecars, v["sha256"]) / fname
        if not path.exists():
            return False
        data = read_json(path)
        return data.get("version") == WTR_VERSION and _same_clips(data, clips)

    def process(lazy, v, clips):
        lang = v["speech_lang"]
        language = audio.language_name(lang)
        has_speech = any((c["transcript"] or "").strip() for c in clips)
        segments, out = [], {str(c["idx"]): "" for c in clips}
        if has_speech and language not in (None, "English"):
            segs, _info = lazy.get().transcribe(
                transcribe.extract_audio(Path(v["path"])), task="translate", language=lang,
                beam_size=5, vad_filter=False, condition_on_previous_text=False)
            segments = [{"start": round(s.start, 3), "end": round(s.end, 3), "text": s.text.strip()}
                        for s in segs]
            kept = {"segments": [s for s in segments if not transcribe.is_stock_phrase(s["text"])]}
            for c in clips:
                out[str(c["idx"])] = transcribe.clip_text(kept, c["start_s"], c["end_s"])
        write_json(exp_dir(sidecars, v["sha256"]) / fname, {
            "version": WTR_VERSION, "model": whisper_model, "language": lang,
            "segments": segments, "clips": out,
        })
        return sum(1 for t in out.values() if t)   # clips with a translation

    factory = model_factory or transcribe.load_model
    return _run(con, stop or StopSignal(), limit, force, is_fresh,
                lambda: _LazyWhisper(factory, whisper_model), process)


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
        visual = load_visual(sidecars, v["sha256"]) \
            if variant in ("composed", "composed_nosum", "composed_tr", *WTR_FILES) else {}
        wtr = load_wtr(sidecars, v["sha256"], variant) if variant in WTR_FILES else {}
        summaries = load_summary(sidecars, v["sha256"]) \
            if variant in ("composed", "composed_novis") else \
            load_summary_tr(sidecars, v["sha256"]) if variant == "composed_tr" else {}
        if not notes:
            raise ExperimentError("no audio.json (run `videosearch audio` first)")
        if variant == "rich" and not captions:
            raise ExperimentError("no caption2 (run `videosearch experiment caption2` first)")
        if variant in ("composed", "composed_nosum", "composed_tr", *WTR_FILES) and not visual:
            raise ExperimentError("no caption_visual (run `videosearch experiment caption-visual`)")
        if variant in ("composed", "composed_novis") and not (
                exp_dir(sidecars, v["sha256"]) / "speech_summary.json").exists():
            raise ExperimentError("no speech_summary (run `videosearch experiment speech-summary`)")
        if variant == "composed_tr" and not (
                exp_dir(sidecars, v["sha256"]) / "speech_tr.json").exists():
            raise ExperimentError("no speech_tr (run `videosearch experiment speech-tr`)")
        if variant in WTR_FILES and not (exp_dir(sidecars, v["sha256"]) / WTR_FILES[variant]).exists():
            model = "large-v3-turbo" if variant == "composed_wtr_turbo" else "large-v3"
            raise ExperimentError(f"no {WTR_FILES[variant]} (run `videosearch experiment "
                                  f"speech-wtr --model {model}`)")
        language = audio.language_name(v["speech_lang"])
        vectors, info = [], {}
        for c in clips:
            text = variant_text(variant, c["transcript"], c["ocr_text"], language,
                                notes.get(c["idx"]), captions.get(c["idx"]),
                                visual.get(c["idx"]), summaries.get(c["idx"]), wtr.get(c["idx"]))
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
