"""Ingest runner: register inbox files, run stages, move files out of the inbox.

A run is stage-major: every stage processes the whole batch before the next
stage starts, so each model is loaded once per batch (the names stage reuses the 8B model loaded for the
caption stage, and the actions stage the captioner loaded for the subjects stage). Each finished stage is
recorded in `video_stages`, so an interrupted run resumes where it stopped.
Files stay in the inbox until every stage is done, then move to the library;
a file whose stage fails moves to `<inbox>/_failed/` with a `.log` next to it.

Every stage is required and part of `pipeline_version`. The stages that were added or
changed after files were ingested (transcribe, translate, audio, caption, names, subjects, actions, characters, embed, preview) can be
back-filled on files already in the library (`Ingest.backfill`), and `Ingest.upgrade` runs all out-of-date ones
in order.

A run can be stopped early by a time limit or a stop request (first Ctrl-C).
The check happens before each file at each stage, so a stop always comes at
the end of a file's stage. Files that finished every stage still move to the
library; the rest stay in the inbox and resume on the next run.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import subprocess
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import (actions, audio, caption, confirmed, db, embed, frames, groups, names, neardup, notes, ocr,
               preview, segment, subjects, tags, transcribe)
from .config import Config
from .fsutil import move_unique, read_json, sha256_file, unique_destination, write_json
from .inbox import arrived, scan_inbox
from .probe import as_dict, decodable_end, probe, rotation

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- stages

def _free_gpu() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _clips(con: sqlite3.Connection, video_id: int) -> list[tuple[int, float, float]]:
    return [tuple(r) for r in con.execute(
        "SELECT idx, start_s, end_s FROM clips WHERE video_id=? ORDER BY idx", (video_id,))]


@dataclass
class Video:
    id: int
    path: Path
    sha256: str
    sidecars: Path  # data/sidecars/<sha256>/


class Stage:
    """One processing step. Subclasses set `name`/`version` and implement `run`."""

    name: str = ""
    version: str = "1"
    backfillable: bool = False  # can be redone on files already in the library (audio, caption, embed)
    # Stages whose output this one builds on; redoing any of them redoes this stage.
    # None means every earlier stage.
    needs: tuple[str, ...] | None = None
    # Stages with the same group share one loaded model: the runner keeps it loaded from one
    # stage to the next instead of unloading and loading it again.
    model_group: str | None = None

    def load(self) -> None:  # e.g. load a model onto the GPU
        pass

    def unload(self) -> None:
        pass

    def run(self, con: sqlite3.Connection, video: Video) -> None:
        raise NotImplementedError


class ProbeStage(Stage):
    name = "probe"
    version = "1"

    def run(self, con: sqlite3.Connection, video: Video) -> None:
        info, raw = probe(video.path)
        start_time = float((raw.get("format") or {}).get("start_time") or 0.0)
        end = decodable_end(video.path, info.duration, start_time)
        if end is not None:
            # A damaged file: the clips and every later stage use only the part that decodes.
            log.warning("%s: picture stops decoding at %.2fs of %.2fs; using the part that decodes",
                        video.path.name, end, info.duration)
            raw["decodable_duration"] = end
            info.duration = end
        write_json(video.sidecars / "probe.json", raw)
        con.execute(
            "UPDATE videos SET duration=?, fps=?, width=?, height=?, vcodec=?, acodec=? WHERE id=?",
            (info.duration, info.fps, info.width, info.height, info.vcodec, info.acodec, video.id),
        )
        log.debug("probe %s: %s", video.path.name, as_dict(info))


class TranscribeStage(Stage):
    """Speech-to-text and spoken language with two Whisper models; writes `transcript.json`.

    The main transcript is at the top level of the file, the other model's in `second` (see
    `transcribe.choose_main`). Clip rows get the main text (`clips.transcript`) and the second
    model's extra words (`clips.heard`): written by the segment stage for a new file, and here
    for a file that already has clips, in place on the clip boundaries it has (the clip rows
    and everything built per clip stay; the stages that read the transcript are redone).
    """

    name = "transcribe"
    version = "2"  # 2: two models (large-v3 main, large-v3-turbo second), credit lines dropped, heard text
    backfillable = True

    def __init__(self, model_factory=None):
        self._factory = model_factory
        self.models = None

    def load(self) -> None:
        load = self._factory or transcribe.load_model
        self.models = (load(transcribe.MODEL), load(transcribe.SECOND_MODEL))

    def unload(self) -> None:
        self.models = None
        _free_gpu()

    def run(self, con: sqlite3.Connection, video: Video) -> None:
        acodec = con.execute("SELECT acodec FROM videos WHERE id=?", (video.id,)).fetchone()[0]
        if acodec:
            result = transcribe.transcribe_both(*self.models, transcribe.extract_audio(video.path))
        else:
            result = {"language": transcribe.UNKNOWN, "language_prob": 0.0,
                      "segments": [], "discarded": None, "no_audio": True}
        data = {"version": self.version, "model": result.get("main_model", transcribe.MODEL),
                **result}
        write_json(video.sidecars / "transcript.json", data)
        con.execute(
            "UPDATE videos SET speech_lang=?, speech_lang_prob=? WHERE id=?",
            (result["language"], result["language_prob"], video.id),
        )
        clips = _clips(con, video.id)   # a file that was segmented already: update them in place
        con.executemany(
            "UPDATE clips SET transcript=?, heard=? WHERE video_id=? AND idx=?",
            [(transcribe.clip_text(data, start, end), transcribe.heard_text(data, start, end),
              video.id, idx) for idx, start, end in clips])
        if result["discarded"]:
            log.info("transcribe %s: discarded (%s): %r", video.path.name,
                     result["discarded"]["reason"], result["discarded"]["text"][:80])
        log.debug("transcribe %s: %s %.2f, %d segment(s), %s", video.path.name,
                  result["language"], result["language_prob"], len(result["segments"]),
                  result.get("choice", "no audio"))


class SegmentStage(Stage):
    """Split the video into clips; writes `clips.json` and the `clips` rows.

    Each clip row also gets the transcript words that fall inside it, and the extra words of
    the second speech model (`heard`).
    """

    name = "segment"
    version = "2"
    # Not redone when the transcript is: the transcribe back-fill updates the clips in place.
    needs = ("probe",)

    def run(self, con: sqlite3.Connection, video: Video) -> None:
        duration = con.execute("SELECT duration FROM videos WHERE id=?", (video.id,)).fetchone()[0]
        cuts: list[float] = []
        method = "whole"
        if duration > segment.WHOLE_FILE_MAX:
            method = "shots"
            try:
                cuts = segment.detect_shots(video.path)
            except Exception as e:  # unreadable by OpenCV: split on time/transcript only
                log.warning("shot detection failed for %s: %s", video.path.name, e)
                method = "fixed"
        transcript_path = video.sidecars / "transcript.json"
        transcript = read_json(transcript_path) if transcript_path.exists() else {}
        sentences = segment.sentence_ends(transcript_path)
        clips = segment.plan_clips(duration, cuts, sentences)

        write_json(video.sidecars / "clips.json", {
            "version": self.version,
            "method": method,
            "duration": duration,
            "shot_cuts": [round(t, 3) for t in cuts],
            "clips": [{"idx": i, "start": c.start, "end": c.end} for i, c in enumerate(clips)],
        })
        con.execute("DELETE FROM clips WHERE video_id=?", (video.id,))
        con.executemany(
            "INSERT INTO clips(video_id, idx, start_s, end_s, transcript, heard) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            [
                (video.id, i, c.start, c.end, transcribe.clip_text(transcript, c.start, c.end),
                 transcribe.heard_text(transcript, c.start, c.end))
                for i, c in enumerate(clips)
            ],
        )
        log.debug("segment %s: %s, %d cut(s), %d clip(s)",
                  video.path.name, method, len(cuts), len(clips))


class TranslateStage(Stage):
    """English text for non-English speech; writes `translation.json` and `clips.translation`.

    Uses Whisper's `translate` task (`transcribe.TRANSLATE_MODEL`) on the audio, with the
    language forced to the one found at transcription. Videos whose speech is English, unknown
    or empty get an empty result and never decode audio or load the model. The model loads on
    the first video that needs it. The translation is part of the embedding text, so redoing
    this stage redoes `embed`; it is not in the keyword indexes.
    """

    name = "translate"
    version = "1"
    backfillable = True
    needs = ("transcribe", "segment")

    def __init__(self, model_factory=None):
        self._factory = model_factory
        self.model = None

    def unload(self) -> None:
        self.model = None
        _free_gpu()

    def _model(self):
        if self.model is None:
            self.model = (self._factory or transcribe.load_model)(transcribe.TRANSLATE_MODEL)
        return self.model

    def run(self, con: sqlite3.Connection, video: Video) -> None:
        lang = con.execute("SELECT speech_lang FROM videos WHERE id=?", (video.id,)).fetchone()[0]
        clips = _clips(con, video.id)
        rows = con.execute("SELECT idx, transcript FROM clips WHERE video_id=?", (video.id,))
        has_speech = any((r["transcript"] or "").strip() for r in rows)
        segments: list[dict] = []
        texts = {idx: "" for idx, _, _ in clips}
        language = audio.language_name(lang)
        if has_speech and language not in (None, "English"):
            segments = transcribe.translate(
                self._model(), transcribe.extract_audio(video.path), lang)
            texts = transcribe.translated_clips(segments, clips)
        write_json(video.sidecars / "translation.json", {
            "version": self.version, "model": transcribe.TRANSLATE_MODEL, "language": lang,
            "segments": segments, "clips": {str(i): t for i, t in texts.items()},
        })
        con.executemany(
            "UPDATE clips SET translation=? WHERE video_id=? AND idx=?",
            [(t or None, video.id, i) for i, t in texts.items()],
        )
        log.debug("translate %s: %s, %d clip(s) translated", video.path.name, lang,
                  sum(1 for t in texts.values() if t))


class OcrStage(Stage):
    """On-screen text per clip and text language; writes `ocr.json`."""

    name = "ocr"
    version = "2"  # 2: Han, kana and Hangul weigh more toward the text-language minimum
    needs = ("probe", "segment")  # not the speech

    def __init__(self, reader_factory=None):
        self._factory = reader_factory
        self.reader = None

    def load(self) -> None:
        self.reader = (self._factory or ocr.Reader)()

    def unload(self) -> None:
        self.reader = None

    def run(self, con: sqlite3.Connection, video: Video) -> None:
        result = ocr.ocr_video(self.reader, video.path, _clips(con, video.id))
        write_json(video.sidecars / "ocr.json", {"version": self.version, **result})
        con.executemany(
            "UPDATE clips SET ocr_text=? WHERE video_id=? AND idx=?",
            [(text, video.id, int(idx)) for idx, text in result["clip_text"].items()],
        )
        con.execute("UPDATE videos SET text_lang=? WHERE id=?", (result["language"], video.id))
        log.debug("ocr %s: %d frame(s), language %s %.2f, scripts %s", video.path.name,
                  len(result["frames"]), result["language"], result["language_prob"],
                  result["scripts"] or "-")


class ThumbStage(Stage):
    """One JPEG thumbnail per clip, from the frame at the clip's middle."""

    name = "thumbs"
    version = "1"
    needs = ("probe", "segment")  # not the speech

    def run(self, con: sqlite3.Connection, video: Video) -> None:
        rows = []
        for idx, start, end in _clips(con, video.id):
            img = frames.extract_frame(video.path, (start + end) / 2, frames.THUMB_MAX_SIDE)
            if img is None:  # middle past the last decodable frame: use the start
                img = frames.extract_frame(video.path, start, frames.THUMB_MAX_SIDE)
            if img is None:
                raise RuntimeError(f"no frame for the thumbnail of clip {idx}")
            rel = f"thumbs/{idx}.jpg"
            frames.save_thumb(img, video.sidecars / rel)
            rows.append((rel, video.id, idx))
        # Re-segmenting can leave fewer clips: drop thumbnails of clips that are gone.
        keep = {Path(rel).name for rel, _, _ in rows}
        for old in (video.sidecars / "thumbs").glob("*.jpg"):
            if old.name not in keep:
                old.unlink()
        con.executemany("UPDATE clips SET thumb_path=? WHERE video_id=? AND idx=?", rows)
        log.debug("thumbs %s: %d", video.path.name, len(rows))


class AudioStage(Stage):
    """Audio notes per clip (language, speech rate, loudness, sound tags); writes `audio.json`.

    The notes are part of the embedding text, so redoing this stage redoes `embed` (not
    captions). Back-fill with `videosearch audio`.
    """

    name = "audio"
    version = "3"  # 3: singing vs speech, no rate for short speech, higher threshold for rare tags
    backfillable = True
    needs = ("probe", "transcribe", "segment")

    def __init__(self, tagger_factory=None):
        self._factory = tagger_factory
        self.tagger = None

    def load(self) -> None:
        self.tagger = (self._factory or audio.load_tagger)()

    def unload(self) -> None:
        self.tagger = None
        _free_gpu()

    def run(self, con: sqlite3.Connection, video: Video) -> None:
        row = con.execute("SELECT acodec, speech_lang FROM videos WHERE id=?", (video.id,)).fetchone()
        transcript_path = video.sidecars / "transcript.json"
        transcript = read_json(transcript_path) if transcript_path.exists() else {}
        samples = transcribe.extract_audio(video.path) if row["acodec"] else None
        clips = {}
        for idx, start, end in _clips(con, video.id):
            part = None
            if samples is not None:
                sr = audio.SAMPLE_RATE
                part = samples[int(start * sr):int(end * sr)]
            clips[str(idx)] = audio.analyse_clip(self.tagger, part, transcript, row["speech_lang"],
                                                 start, end)
        write_json(video.sidecars / "audio.json", {
            "version": self.version, "tagger": audio.TAGGER_MODEL, "no_audio": samples is None,
            "speech_lang": row["speech_lang"], "tag_threshold": audio.TAG_THRESHOLD,
            "rare_threshold": audio.RARE_THRESHOLD,
            "clips": clips,
        })
        log.debug("audio %s: %d clip(s)", video.path.name, len(clips))


class _SharedModel:
    """A model that stages use one after the other (caption and names; subjects and actions)."""

    def __init__(self) -> None:
        self.model = None

    def get(self, factory):
        if self.model is None:
            self.model = factory()
        return self.model

    def free(self) -> None:
        self.model = None
        _free_gpu()


class CaptionStage(Stage):
    """Visual caption per clip; writes `captions.json` and `clips.caption`.

    The caption comes from the frames alone: the 8B model of the names stage sees eight frames
    in time order (`caption.CAPTION_PROMPT`); the reply is cleaned by `clean_visual`. It is part
    of the embedding text, so redoing this stage redoes `embed`.
    """

    name = "caption"
    # 3: the 8B model of the names stage, eight frames at max side 640 as separate images, a
    #    prompt that asks for the order things happen in
    # 2: visual prompt (people, actions, setting, footage type, quoted on-screen text)
    version = "3"
    backfillable = True
    needs = ("segment",)  # frames only: no transcript, on-screen text or audio notes
    model_group = "namer"

    def __init__(self, model_factory=None, shared: _SharedModel | None = None):
        self._factory = model_factory
        self._shared = shared or _SharedModel()
        self.model = None

    def load(self) -> None:
        self.model = self._shared.get(self._factory or names.load_namer)

    def unload(self) -> None:
        self.model = None
        self._shared.free()

    def run(self, con: sqlite3.Connection, video: Video) -> None:
        captions, raw = {}, {}
        for idx, start, end in _clips(con, video.id):
            text = caption.stage_caption_clip(self.model, video.path, start, end)
            captions[str(idx)] = caption.clean_visual(text)
            if captions[str(idx)] != text.strip():
                raw[str(idx)] = text
        write_json(video.sidecars / "captions.json", {
            "version": self.version, "model": caption.CAPTION_MODEL,
            "frames": caption.CAPTION_FRAMES, "frame_max_side": caption.CAPTION_FRAME_MAX_SIDE,
            "max_new_tokens": caption.CAPTION_MAX_NEW_TOKENS,
            "prompt": caption.CAPTION_PROMPT, "clips": captions, "uncleaned": raw,
        })
        con.executemany(
            "UPDATE clips SET caption=? WHERE video_id=? AND idx=?",
            [(text, video.id, int(idx)) for idx, text in captions.items()],
        )
        log.debug("caption %s: %d clip(s)", video.path.name, len(captions))


class SubjectsStage(Stage):
    """The main subjects of each clip; writes `subjects.json` and `clips.subjects`.

    The captioner model lists the subjects from the same frames as the caption; the reply is
    normalised by `subjects.normalize_subjects`. They feed the keyword indexes and the search's
    subject retriever, not the embedding text, so redoing this stage redoes nothing else.
    """

    name = "subjects"
    version = "1"
    backfillable = True
    needs = ("segment",)
    model_group = "captioner"

    def __init__(self, model_factory=None, shared: _SharedModel | None = None):
        self._factory = model_factory
        self._shared = shared or _SharedModel()
        self.model = None

    def load(self) -> None:
        self.model = self._shared.get(self._factory or caption.load_model)

    def unload(self) -> None:
        self.model = None
        self._shared.free()

    def run(self, con: sqlite3.Connection, video: Video) -> None:
        found, raw = {}, {}
        for idx, start, end in _clips(con, video.id):
            text = caption.subjects_clip(self.model, video.path, start, end)
            raw[str(idx)] = text
            found[str(idx)] = subjects.normalize_subjects(text)
        write_json(video.sidecars / "subjects.json", {
            "version": self.version, "model": caption.MODEL, "frames": caption.FRAMES,
            "frame_max_side": caption.FRAME_MAX_SIDE,
            "max_new_tokens": caption.SUBJECTS_MAX_NEW_TOKENS,
            "prompt": caption.SUBJECTS_PROMPT, "clips": found, "raw": raw,
        })
        con.executemany(
            "UPDATE clips SET subjects=? WHERE video_id=? AND idx=?",
            [(subjects.join_subjects(v), video.id, int(idx)) for idx, v in found.items()],
        )
        log.debug("subjects %s: %d clip(s)", video.path.name, len(found))


class ActionsStage(Stage):
    """Who does what in each clip; writes `actions.json`, `clips.actions` and `clips.mouth`.

    The captioner model answers two prompts on the same frames (decoded once per clip): a list
    of short subject + verb phrases (`actions.normalize_actions`) and a yes/no question about
    singing, talking or moving a mouth (`actions.parse_mouth`). A mouth that moves adds a
    derived phrase (`actions.derive`) that depends on the clip's transcript and on music in the
    audio notes, so this stage needs `transcribe`, `segment` and `audio`: redoing any of them
    redoes it. The text feeds the search's action retriever, not the embedding text.
    """

    name = "actions"
    version = "1"
    backfillable = True
    needs = ("transcribe", "segment", "audio")
    model_group = "captioner"

    def __init__(self, model_factory=None, shared: _SharedModel | None = None):
        self._factory = model_factory
        self._shared = shared or _SharedModel()
        self.model = None

    def load(self) -> None:
        self.model = self._shared.get(self._factory or caption.load_model)

    def unload(self) -> None:
        self.model = None
        self._shared.free()

    def run(self, con: sqlite3.Connection, video: Video) -> None:
        music = actions.music_by_clip(video.sidecars)
        transcripts = {r["idx"]: r["transcript"] for r in con.execute(
            "SELECT idx, transcript FROM clips WHERE video_id=?", (video.id,))}
        out, rows = {}, []
        for idx, start, end in _clips(con, video.id):
            raw_actions, raw_mouth = caption.actions_and_mouth_clip(self.model, video.path, start, end)
            phrases = actions.normalize_actions(raw_actions)
            mouth = actions.parse_mouth(raw_mouth)
            final = actions.derive(phrases, mouth, transcripts.get(idx), music.get(idx, False))
            known = bool(raw_mouth.strip())
            out[str(idx)] = {
                "raw_actions": raw_actions, "raw_mouth": raw_mouth, "phrases": phrases,
                "subjects": [actions.phrase_parts(p)[0] for p in phrases],
                "mouth": {"yes": mouth.yes, "who": mouth.who},
                "derived": final[len(phrases):], "actions": final,
            }
            rows.append((actions.join_actions(final), int(mouth.yes) if known else None,
                         video.id, idx))
        write_json(video.sidecars / "actions.json", {
            "version": self.version, "model": caption.MODEL, "frames": caption.FRAMES,
            "frame_max_side": caption.FRAME_MAX_SIDE,
            "max_new_tokens": {"actions": caption.ACTIONS_MAX_NEW_TOKENS,
                               "mouth": caption.MOUTH_MAX_NEW_TOKENS},
            "prompts": {"actions": caption.ACTIONS_PROMPT, "mouth": caption.MOUTH_PROMPT},
            "clips": out,
        })
        con.executemany("UPDATE clips SET actions=?, mouth=? WHERE video_id=? AND idx=?", rows)
        log.debug("actions %s: %d clip(s)", video.path.name, len(out))


class CharactersStage(Stage):
    """Characters recognised in each clip; writes `characters.json` and `clips.characters`.

    An image tagger scores eight frames per clip; a character tag is kept when its best frame
    reaches `names.CHARACTER_MIN`. The sidecar also holds every tag at or above `names.STORE_MIN`
    with its best probability and frame count, so the threshold can change without a rerun.
    Feeds the search's names retriever, not the embedding text.
    """

    name = "characters"
    version = "1"
    backfillable = True
    needs = ("segment",)
    model_group = "tagger"

    def __init__(self, model_factory=None):
        self._factory = model_factory
        self.model = None

    def load(self) -> None:
        self.model = (self._factory or names.load_tagger)()

    def unload(self) -> None:
        self.model = None
        _free_gpu()

    def run(self, con: sqlite3.Connection, video: Video) -> None:
        out, rows = {}, []
        for idx, start, end in _clips(con, video.id):
            stored, kept = names.summarise_characters(
                names.characters_clip(self.model, video.path, start, end))
            found = names.characters_from_tags(kept)
            out[str(idx)] = {"tags": stored, "kept": kept, "characters": found}
            rows.append((names.join_entries(found), video.id, idx))
        write_json(video.sidecars / "characters.json", {
            "version": self.version, "model": names.TAGGER_MODEL, "frames": names.TAGGER_FRAMES,
            "frame_max_side": names.TAGGER_MAX_SIDE, "character_min": names.CHARACTER_MIN,
            "store_min": names.STORE_MIN, "clips": out,
        })
        con.executemany("UPDATE clips SET characters=? WHERE video_id=? AND idx=?", rows)
        log.debug("characters %s: %d clip(s)", video.path.name, len(out))


class NamesStage(Stage):
    """Named things (characters, people, games, shows, brands, logos) in each clip; writes
    `names.json` and `clips.names`.

    A vision-language model sees three still frames per clip and names what it is sure of;
    the reply is cleaned by `names.parse_reply`. Feeds the search's names retriever, not the
    embedding text.
    """

    name = "names"
    version = "1"
    backfillable = True
    needs = ("segment",)
    model_group = "namer"

    def __init__(self, model_factory=None, shared: _SharedModel | None = None):
        self._factory = model_factory
        self._shared = shared or _SharedModel()
        self.model = None

    def load(self) -> None:
        self.model = self._shared.get(self._factory or names.load_namer)

    def unload(self) -> None:
        self.model = None
        self._shared.free()

    def run(self, con: sqlite3.Connection, video: Video) -> None:
        out, rows = {}, []
        for idx, start, end in _clips(con, video.id):
            raw = names.names_clip(self.model, video.path, start, end)
            found = names.parse_reply(raw)
            out[str(idx)] = {"raw": raw, "names": found}
            rows.append((names.join_entries(found), video.id, idx))
        write_json(video.sidecars / "names.json", {
            "version": self.version, "model": names.NAMER_MODEL, "frames": names.NAMER_FRAMES,
            "frame_max_side": names.NAMER_MAX_SIDE, "max_new_tokens": names.NAMER_MAX_NEW_TOKENS,
            "prompt": names.NAMES_PROMPT, "clips": out,
        })
        con.executemany("UPDATE clips SET names=? WHERE video_id=? AND idx=?", rows)
        log.debug("names %s: %d clip(s)", video.path.name, len(out))


class EmbedStage(Stage):
    """One vector per clip from its frames plus the clip's text (`embed.clip_text`).

    The text is the visual caption, the audio notes, the speech (with its language and, for
    non-English speech, its English translation) and the on-screen text. Writes `embed.npy` (float16, one row per clip index) and
    `embed.json`, and the `clip_vec` rows. The version includes a hash of the model,
    preprocessing and text-format settings, so changing them re-embeds on back-fill.
    """

    name = "embed"
    version = f"2-{embed.settings_hash()}"
    backfillable = True
    needs = ("probe", "transcribe", "segment", "translate", "ocr", "audio", "caption")

    def __init__(self, model_factory=None):
        self._factory = model_factory
        self.model = None

    def load(self) -> None:
        self.model = (self._factory or embed.load_model)()

    def unload(self) -> None:
        self.model = None
        _free_gpu()

    def run(self, con: sqlite3.Connection, video: Video) -> None:
        row = con.execute("SELECT fps, speech_lang FROM videos WHERE id=?", (video.id,)).fetchone()
        language = audio.language_name(row["speech_lang"])
        notes = audio.load_notes(video.sidecars)
        rows = con.execute(
            "SELECT id, idx, start_s, end_s, transcript, heard, translation, ocr_text, caption FROM clips "
            "WHERE video_id=? ORDER BY idx", (video.id,)).fetchall()
        vectors, info = [], {}
        for r in rows:
            vec, n, shortened = embed.embed_clip(
                self.model, video.path, r["start_s"], r["end_s"], row["fps"],
                embed.clip_text(r["caption"], notes.get(r["idx"]), r["transcript"], language,
                                r["ocr_text"], r["translation"], r["heard"]))
            vectors.append(vec)
            info[str(r["idx"])] = {"frames": n, "text_shortened": shortened}
        arr = np.stack(vectors).astype(np.float16)
        # Store what the sidecar holds, so a rebuild from it gives identical results.
        embed.store_vectors(con, [r["id"] for r in rows], arr.astype(np.float32))
        np.save(video.sidecars / "embed.npy", arr)
        revision = getattr(self.model, "revision", None)
        write_json(video.sidecars / "embed.json", {
            "version": self.version, "model": embed.MODEL, "revision": revision,
            "dims": embed.DIMS, "settings": embed.settings(), "clips": info,
        })
        embed.save_meta(con, revision)
        log.debug("embed %s: %d clip(s)", video.path.name, len(rows))


class PreviewStage(Stage):
    """A fixed-size `preview.mp4` for the page when the picture size changes mid-stream
    (`preview.py`); removes a stale one otherwise. A failed encode only logs a warning: the
    page then plays the original file."""

    name = "preview"
    version = "1"
    backfillable = True
    needs = ("probe",)

    def run(self, con: sqlite3.Connection, video: Video) -> None:
        dest = preview.preview_path(video.sidecars)
        sizes = preview.keyframe_sizes(video.path)
        if len(sizes) <= 1:
            dest.unlink(missing_ok=True)
            return
        try:
            raw = read_json(video.sidecars / "probe.json")
        except (OSError, ValueError):
            raw = {}
        stream = next((s for s in raw.get("streams") or [] if s.get("codec_type") == "video"), {})
        size = preview.preview_size(sizes, rotated=rotation(stream) in (90, 270))
        try:
            preview.make_preview(video.path, dest, size)
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as e:
            log.warning("%s: no preview copy (%s); the page plays the original", video.path.name, e)
            dest.unlink(missing_ok=True)
            return
        log.info("%s: picture size changes (%d sizes); wrote a %dx%d preview copy",
                 video.path.name, len(sizes), *size)


def default_stages() -> list[Stage]:
    # Transcribe runs before segmentation: long files are split at sentence ends.
    # Translation, OCR, thumbnails, audio notes, captions and embeddings work per clip, so they
    # run after segmentation. The embedding text holds the translation, caption and audio notes,
    # so it comes last.
    # The caption and names stages share the 8B vision model, so they sit together; subjects and
    # actions follow and share the 2B captioner (actions come after transcription, segmentation
    # and audio, whose output they use). Characters load their own model, so they come last
    # before the embedding.
    shared_namer, shared = _SharedModel(), _SharedModel()
    return [ProbeStage(), TranscribeStage(), SegmentStage(), TranslateStage(), OcrStage(), ThumbStage(),
            AudioStage(), CaptionStage(shared=shared_namer), NamesStage(shared=shared_namer),
            SubjectsStage(shared=shared), ActionsStage(shared=shared), CharactersStage(),
            EmbedStage(), PreviewStage()]


def pipeline_version(stages: list[Stage]) -> str:
    spec = ";".join(f"{s.name}={s.version}" for s in stages)
    return hashlib.sha256(spec.encode()).hexdigest()[:12]


# --------------------------------------------------------------------------- stopping

class StopSignal:
    """When to stop a run early: a deadline (epoch seconds) and/or a stop request."""

    def __init__(self, deadline: float | None = None, clock=time.time):
        self.deadline = deadline
        self.requested = False  # set by the first Ctrl-C
        self._clock = clock

    def reason(self) -> str | None:
        if self.requested:
            return "interrupted"
        if self.deadline is not None and self._clock() >= self.deadline:
            return "time limit"
        return None


# --------------------------------------------------------------------------- results

@dataclass
class IngestResult:
    job_id: int
    new: int = 0
    resumed: int = 0
    duplicates: int = 0
    restored: int = 0         # an indexed file that was missing from the library came back
    done: int = 0
    failed: int = 0
    waiting: int = 0          # still arriving: modified too recently, still changing or incomplete
    changed: int = 0          # changed while being hashed
    left_for_next_run: int = 0
    unfinished: int = 0       # stopped part-way; stays in the inbox and resumes
    possible_duplicates: int = 0  # near-duplicate pairs newly flagged after the run
    regrouped: int = 0        # files the automatic grouping moved after the run
    stopped: str | None = None  # why the run stopped early ("time limit", "interrupted")
    failures: list[str] = field(default_factory=list)

    def counts(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k not in ("job_id", "failures")}


@dataclass
class BackfillResult:
    job_id: int
    done: int = 0
    failed: int = 0
    missing: int = 0          # library file not found (moved or deleted)
    left_for_next_run: int = 0
    possible_duplicates: int = 0  # near-duplicate pairs newly flagged (embed back-fill only)
    regrouped: int = 0        # files the automatic grouping moved (embed back-fill only)
    stopped: str | None = None
    failures: list[str] = field(default_factory=list)

    def counts(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k not in ("job_id", "failures")}


@dataclass
class UpgradeResult:
    job_id: int
    done: int = 0             # videos whose out-of-date stages are all current now
    failed: int = 0           # videos where a stage failed
    missing: int = 0
    left_for_next_run: int = 0
    possible_duplicates: int = 0  # near-duplicate pairs newly flagged after the upgrade
    regrouped: int = 0        # files the automatic grouping moved after the upgrade
    stopped: str | None = None
    stages: dict[str, int] = field(default_factory=dict)   # stage -> videos it ran for
    failures: list[str] = field(default_factory=list)

    def counts(self) -> dict:
        out = {k: v for k, v in self.__dict__.items() if k not in ("job_id", "failures", "stages")}
        out.update({f"{name}_done": n for name, n in self.stages.items()})
        return out


def _pending_rows(con: sqlite3.Connection, stage: Stage) -> list[sqlite3.Row]:
    """Library videos (done, not duplicates) that lack `stage` at its current version."""
    return con.execute(
        "SELECT v.id, v.path, v.sha256 FROM videos v "
        "LEFT JOIN video_stages s ON s.video_id=v.id AND s.stage=? AND s.version=? "
        "WHERE v.status='done' AND v.duplicate_of IS NULL AND v.missing=0 AND s.video_id IS NULL "
        "ORDER BY v.id",
        (stage.name, stage.version),
    ).fetchall()


def out_of_date(con: sqlite3.Connection, stages: list[Stage] | None = None) -> dict[str, list[int]]:
    """Library video ids per back-fillable stage that need it run (missing or an old version).

    A stage also counts a video whose back-fillable inputs are out of date, since redoing
    those redoes it (a video with an old caption needs `embed` too). Keys are in stage order."""
    out: dict[str, list[int]] = {}
    for stage in stages if stages is not None else default_stages():
        if not stage.backfillable:
            continue
        ids = {r["id"] for r in _pending_rows(con, stage)}
        for dep in (out.keys() if stage.needs is None else stage.needs):
            ids |= set(out.get(dep, ()))
        out[stage.name] = sorted(ids)
    return out


# --------------------------------------------------------------------------- runner

def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Ingest:
    def __init__(self, cfg: Config, con: sqlite3.Connection, stages: list[Stage] | None = None,
                 stop: StopSignal | None = None,
                 progress: Callable[[dict], None] | None = None):
        self.cfg = cfg
        self.con = con
        self.stages = default_stages() if stages is None else stages
        self.stop = stop or StopSignal()
        self.progress = progress  # called with {stage, done, total, file} as the run advances
        self.version = pipeline_version(self.stages)
        self._held: Stage | None = None   # a loaded stage whose model the next stage may reuse

    def _report(self, stage: str, done: int, total: int, file: str | None = None) -> None:
        """Tell the progress callback (if any) where the run is; its errors never stop a run."""
        if self.progress is None:
            return
        try:
            self.progress({"stage": stage, "done": done, "total": total, "file": file})
        except Exception:
            log.debug("progress callback failed", exc_info=True)

    def _stopping(self, result: IngestResult | BackfillResult) -> bool:
        """True once the run should stop; logs the reason the first time."""
        if result.stopped is None:
            result.stopped = self.stop.reason()
            if result.stopped:
                log.warning("stopping (%s): finished files are kept, the rest resume on the "
                            "next run", result.stopped)
        return result.stopped is not None

    def _start_job(self, kind: str, limit: int | None) -> int:
        until = None
        if self.stop.deadline is not None:
            until = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.stop.deadline))
        return self.con.execute(
            "INSERT INTO jobs(kind, limit_files, until_time) VALUES (?, ?, ?)", (kind, limit, until)
        ).lastrowid

    # -- registration -------------------------------------------------------

    def _sidecars(self, sha: str) -> Path:
        return self.cfg.folders.sidecars / sha

    def _register(self, path: Path, result: IngestResult) -> Video | None:
        """Hash a ready inbox file and decide: new, resume, retry or duplicate."""
        st = path.stat()
        sha = sha256_file(path)
        st2 = path.stat()
        if (st.st_size, st.st_mtime) != (st2.st_size, st2.st_mtime):
            log.info("skip %s: changed while hashing", path.name)
            result.changed += 1
            return None

        con = self.con
        original = con.execute(
            "SELECT id, path, status, missing FROM videos "
            "WHERE sha256=? AND duplicate_of IS NULL AND status IN ('processing', 'done') "
            "ORDER BY id LIMIT 1",
            (sha,),
        ).fetchone()

        if original is not None and original["missing"]:
            # The library copy was lost and this file is it again: put it back, keep the index.
            self._restore_missing(path, original["id"])
            result.restored += 1
            return None

        if original is not None:
            same_file = original["path"] == str(path)
            renamed = original["status"] == "processing" and not Path(original["path"]).exists()
            if same_file or renamed:
                if renamed:
                    con.execute(
                        "UPDATE videos SET path=?, orig_name=? WHERE id=?",
                        (str(path), path.name, original["id"]),
                    )
                log.info("resume %s", path.name)
                result.resumed += 1
                return Video(original["id"], path, sha, self._sidecars(sha))
            self._record_duplicate(path, sha, st, original["id"])
            result.duplicates += 1
            return None

        failed = con.execute(
            "SELECT id FROM videos WHERE sha256=? AND status='failed' ORDER BY id LIMIT 1", (sha,)
        ).fetchone()
        con.execute("BEGIN")
        if failed is not None:
            # The user put a previously failed file back: retry from scratch.
            vid = failed["id"]
            con.execute("DELETE FROM video_stages WHERE video_id=?", (vid,))
            con.execute(
                "UPDATE videos SET path=?, orig_name=?, size=?, mtime=?, status='processing', "
                "error=NULL WHERE id=?",
                (str(path), path.name, st.st_size, st.st_mtime, vid),
            )
            log.info("retry %s", path.name)
        else:
            vid = con.execute(
                "INSERT INTO videos(sha256, path, orig_name, size, mtime, status) "
                "VALUES (?, ?, ?, ?, ?, 'processing')",
                (sha, str(path), path.name, st.st_size, st.st_mtime),
            ).lastrowid
            log.info("new %s", path.name)
            tags.restore_from_sidecar(con, vid, self._sidecars(sha))
            notes.restore_from_sidecar(con, vid, self._sidecars(sha))
            confirmed.restore_from_sidecar(con, vid, self._sidecars(sha))
        con.execute("COMMIT")
        result.new += 1
        return Video(vid, path, sha, self._sidecars(sha))

    def _restore_missing(self, path: Path, video_id: int) -> None:
        dest = unique_destination(self.cfg.folders.library, path.name)
        con = self.con
        con.execute("BEGIN")
        try:
            con.execute("UPDATE videos SET path=?, orig_name=?, missing=0 WHERE id=?",
                        (str(dest), path.name, video_id))
            self._move(path, dest)
        except BaseException:
            con.execute("ROLLBACK")
            raise
        con.execute("COMMIT")
        log.info("restored %s (video %d was missing from the library)", path.name, video_id)

    def _record_duplicate(self, path: Path, sha: str, st: os.stat_result, original_id: int) -> None:
        dest = unique_destination(self.cfg.folders.library, path.name)
        con = self.con
        con.execute("BEGIN")
        try:
            con.execute(
                "INSERT INTO videos(sha256, path, orig_name, size, mtime, status, duplicate_of, "
                "ingested_at) VALUES (?, ?, ?, ?, ?, 'duplicate', ?, ?)",
                (sha, str(dest), path.name, st.st_size, st.st_mtime, original_id, _utc_now()),
            )
            self._move(path, dest)
        except BaseException:
            con.execute("ROLLBACK")
            raise
        con.execute("COMMIT")
        log.info("duplicate %s -> %s (of video %d)", path.name, dest.name, original_id)

    # -- moving files -------------------------------------------------------

    @staticmethod
    def _move(src: Path, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():  # never overwrite
            raise FileExistsError(dest)
        os.rename(src, dest)

    def _finish(self, video: Video) -> None:
        # With automatic grouping a finished file waits in the unsorted folder for the regroup
        # pass; without it, it goes to the library folder itself.
        folder = self.cfg.folders.library
        if self.cfg.groups.enabled:
            folder = folder / self.cfg.groups.unsorted_folder
        dest = unique_destination(folder, video.path.name)
        con = self.con
        con.execute("BEGIN")
        try:
            con.execute(
                "UPDATE videos SET path=?, status='done', ingested_at=?, pipeline_version=? "
                "WHERE id=?",
                (str(dest), _utc_now(), self.version, video.id),
            )
            self._move(video.path, dest)
        except BaseException:
            con.execute("ROLLBACK")
            raise
        con.execute("COMMIT")
        log.info("done %s -> %s", video.path.name, dest.relative_to(self.cfg.folders.library))

    def _fail(self, video: Video | None, path: Path, stage: str, err: BaseException) -> None:
        detail = "".join(traceback.format_exception(err)).rstrip()
        summary = f"{stage}: {type(err).__name__}: {err}"
        log.error("failed %s at %s", path.name, summary)
        try:
            dest = move_unique(path, self.cfg.folders.failed)
        except OSError as move_err:
            log.error("could not move %s to _failed: %s", path.name, move_err)
            dest = path
        else:
            dest.with_name(dest.name + ".log").write_text(
                f"file:  {path.name}\nstage: {stage}\ntime:  {_utc_now()}\n\n{detail}\n",
                encoding="utf-8",
            )
        if video is not None:
            self.con.execute(
                "UPDATE videos SET path=?, status='failed', error=? WHERE id=?",
                (str(dest), summary, video.id),
            )

    # -- main loop ----------------------------------------------------------

    def _load(self, stage: Stage) -> None:
        """Load `stage`'s model; a model kept from the stage before is reused when it is the
        same one (same `model_group`) and freed first otherwise."""
        if self._held is not None and (stage.model_group is None
                                       or stage.model_group != self._held.model_group):
            self._release_held()
        stage.load()

    def _unload(self, stage: Stage) -> None:
        """Free `stage`'s model, unless a stage of the same group may follow: that one then
        reuses it (it is freed by the next `_load` of another group or by `_release_held`)."""
        if stage.model_group is None:
            stage.unload()
        else:
            self._held = stage

    def _release_held(self) -> None:
        held, self._held = self._held, None
        if held is not None:
            held.unload()

    def _stage_done(self, video: Video, stage: Stage) -> bool:
        row = self.con.execute(
            "SELECT version FROM video_stages WHERE video_id=? AND stage=?", (video.id, stage.name)
        ).fetchone()
        return row is not None and row["version"] == stage.version

    def _run_stage(self, stage: Stage, video: Video) -> Exception | None:
        """Run one stage on one video in a transaction; return the error, if any."""
        con = self.con
        # Later stages build on this one's output, so redoing it redoes them.
        pos = [s.name for s in self.stages].index(stage.name)
        later = [s.name for s in self.stages[pos + 1:]
                 if s.needs is None or stage.name in s.needs]
        video.sidecars.mkdir(parents=True, exist_ok=True)
        con.execute("BEGIN")
        try:
            stage.run(con, video)
            con.execute(
                "INSERT OR REPLACE INTO video_stages(video_id, stage, version) VALUES (?, ?, ?)",
                (video.id, stage.name, stage.version),
            )
            con.executemany(
                "DELETE FROM video_stages WHERE video_id=? AND stage=?",
                [(video.id, name) for name in later],
            )
            con.execute("COMMIT")
        except Exception as e:
            con.execute("ROLLBACK")
            return e
        return None

    def run(self, limit: int | None = None, now: float | None = None) -> IngestResult:
        con = self.con
        job_id = self._start_job("ingest", limit)
        result = IngestResult(job_id)
        status, error = "failed", None
        try:
            stable = self.cfg.ingest.stable_seconds
            scan = scan_inbox(self.cfg.folders.inbox, stable, now)
            if stable > 0 and scan.ready:
                self._report("check", 0, len(scan.ready))   # the arrival checks take a moment
            ready, arriving = arrived(scan.ready, stable, now)
            result.waiting = len(scan.waiting) + len(arriving)
            if limit:
                result.left_for_next_run = max(0, len(ready) - limit)
                ready = ready[:limit]

            batch: list[Video] = []
            self._report("register", 0, len(ready))
            for i, path in enumerate(ready):
                self._report("register", i, len(ready), path.name)
                if self._stopping(result):
                    result.left_for_next_run += len(ready) - i
                    break
                try:
                    video = self._register(path, result)
                except Exception as e:  # unreadable file, etc.
                    if con.in_transaction:
                        con.execute("ROLLBACK")
                    self._fail(None, path, "register", e)
                    result.failed += 1
                    result.failures.append(path.name)
                    continue
                if video is not None:
                    batch.append(video)
            self._report("register", len(ready), len(ready))

            for stage in self.stages:
                if self._stopping(result):
                    break
                todo = [v for v in batch if not self._stage_done(v, stage)]
                if not todo:
                    continue
                log.info("stage %s: %d file(s)", stage.name, len(todo))
                self._report(stage.name, 0, len(todo))
                self._load(stage)
                try:
                    for i, video in enumerate(todo):
                        if self._stopping(result):
                            break
                        self._report(stage.name, i, len(todo), video.path.name)
                        err = self._run_stage(stage, video)
                        if err is not None:
                            self._fail(video, video.path, stage.name, err)
                            result.failed += 1
                            result.failures.append(video.path.name)
                            batch.remove(video)
                    self._report(stage.name, len(todo), len(todo))
                finally:
                    self._unload(stage)

            for video in batch:
                if not all(self._stage_done(video, s) for s in self.stages):  # stopped part-way
                    result.unfinished += 1
                    log.info("unfinished %s: stays in the inbox", video.path.name)
                    continue
                try:
                    self._finish(video)
                    result.done += 1
                except Exception as e:
                    self._fail(video, video.path, "move", e)
                    result.failed += 1
                    result.failures.append(video.path.name)

            if result.done:
                result.possible_duplicates = self._near_duplicates()
                result.regrouped = self._regroup()
            status, error = ("stopped" if result.stopped else "done"), None
        except BaseException as e:
            status, error = ("stopped" if isinstance(e, KeyboardInterrupt) else "failed"), repr(e)
            raise
        finally:
            self._release_held()
            if con.in_transaction:
                con.execute("ROLLBACK")
            con.execute(
                "UPDATE jobs SET finished_at=strftime('%Y-%m-%dT%H:%M:%fZ', 'now'), status=?, "
                "counts=?, error=? WHERE id=?",
                (status, json.dumps(result.counts()), error, job_id),
            )
        return result

    # -- back-fill ----------------------------------------------------------

    def pending(self, stage: Stage) -> list[Video]:
        """Library videos (done, not duplicates) that lack `stage` at its current version."""
        return [Video(r["id"], Path(r["path"]), r["sha256"], self._sidecars(r["sha256"]))
                for r in _pending_rows(self.con, stage)]

    def _stamp_version(self, video: Video) -> None:
        """Record the pipeline version on a video whose stages are all current."""
        if all(self._stage_done(video, s) for s in self.stages):
            self.con.execute("UPDATE videos SET pipeline_version=? WHERE id=?",
                             (self.version, video.id))

    def _run_backfill(self, stage: Stage, todo: list[Video], result: BackfillResult | UpgradeResult,
                      failed_ids: set[int]) -> int:
        """Run `stage` over library files that are present (a missing file is counted once in
        `result.missing`). A failure is logged and the file is tried again next time. Returns
        the number of files the stage ran for."""
        present = []
        for video in todo:
            if video.path.exists():
                present.append(video)
            else:
                log.warning("%s: missing from the library: %s", stage.name, video.path)
                if video.id not in failed_ids:
                    failed_ids.add(video.id)
                    result.missing += 1
        if present and self._stopping(result):
            result.left_for_next_run += len(present)
            return 0
        ran = 0
        if present:
            log.info("stage %s: %d file(s)", stage.name, len(present))
            self._report(stage.name, 0, len(present))
            self._load(stage)
            try:
                for i, video in enumerate(present):
                    if self._stopping(result):
                        result.left_for_next_run += len(present) - i
                        break
                    self._report(stage.name, i, len(present), video.path.name)
                    err = self._run_stage(stage, video)
                    if err is None:
                        ran += 1
                        self._stamp_version(video)
                        continue
                    log.error("%s failed for %s: %s: %s", stage.name, video.path.name,
                              type(err).__name__, err)
                    log.debug("".join(traceback.format_exception(err)).rstrip())
                    result.failed += 1
                    result.failures.append(video.path.name)
                    failed_ids.add(video.id)
                self._report(stage.name, len(present), len(present))
            finally:
                self._unload(stage)
        return ran

    def _near_duplicates(self) -> int:
        """Compare the videos embedded since the last check with the library; returns the number
        of pairs newly flagged. Never raises: a failure here must not fail the run."""
        r = neardup.update_quietly(self.cfg, self.con)
        if r is not None and r.flagged_new:
            log.info("%d possible duplicate pair(s) found", r.flagged_new)
        return r.flagged_new if r is not None else 0

    def _regroup(self) -> int:
        """Put the new videos into groups (and tidy the others); returns the files moved.
        Never raises: a failure here must not fail the run."""
        r = groups.update_quietly(self.cfg, self.con)
        if r is not None and r.moved:
            log.info("automatic grouping moved %d file(s)", r.moved)
        return r.moved if r is not None else 0

    def _finish_job(self, job_id: int, result, status: str, error: str | None) -> None:
        self._release_held()
        if self.con.in_transaction:
            self.con.execute("ROLLBACK")
        self.con.execute(
            "UPDATE jobs SET finished_at=strftime('%Y-%m-%dT%H:%M:%fZ', 'now'), status=?, "
            "counts=?, error=? WHERE id=?",
            (status, json.dumps(result.counts()), error, job_id),
        )

    def backfill(self, stage_name: str, limit: int | None = None) -> BackfillResult:
        """Run a stage again on library files that lack it at its current version (never run,
        or an older version).

        Files stay where they are; a failure is logged and the file is tried
        again on the next back-fill.
        """
        stage = next(s for s in self.stages if s.name == stage_name)
        if not stage.backfillable:
            raise ValueError(f"stage {stage_name} cannot be back-filled")
        job_id = self._start_job(stage_name, limit)
        result = BackfillResult(job_id)
        status, error = "failed", None
        try:
            todo = self.pending(stage)
            if limit:
                result.left_for_next_run = max(0, len(todo) - limit)
                todo = todo[:limit]
            result.done = self._run_backfill(stage, todo, result, set())
            if stage_name == "embed" and result.done:
                result.possible_duplicates = self._near_duplicates()
                result.regrouped = self._regroup()
            status = "stopped" if result.stopped else "done"
        except BaseException as e:
            status, error = ("stopped" if isinstance(e, KeyboardInterrupt) else "failed"), repr(e)
            raise
        finally:
            self._finish_job(job_id, result, status, error)
        return result

    def upgrade(self, limit: int | None = None) -> UpgradeResult:
        """Bring library files up to date: run every out-of-date back-fillable stage, in
        pipeline order (translate, audio, caption, names, subjects, actions, characters, embed, preview), on the first `limit` out-of-date files.

        Each model loads once per stage. A file where a stage failed skips its later stages
        (they would build on stale output) and is tried again on the next upgrade."""
        job_id = self._start_job("upgrade", limit)
        result = UpgradeResult(job_id)
        status, error = "failed", None
        try:
            stale = out_of_date(self.con, self.stages)
            ids = sorted(set().union(*stale.values())) if stale else []
            overflow = 0
            if limit:
                overflow = max(0, len(ids) - limit)
                ids = ids[:limit]
            chosen = set(ids)
            failed_ids: set[int] = set()
            for stage in self.stages:
                if stage.name not in stale or self._stopping(result):
                    continue
                # Re-read: redoing an earlier stage resets the markers of the stages that need it.
                todo = [v for v in self.pending(stage) if v.id in chosen and v.id not in failed_ids]
                if not todo:
                    continue
                result.stages[stage.name] = self._run_backfill(stage, todo, result, failed_ids)
            if result.stages.get("embed"):
                result.possible_duplicates = self._near_duplicates()
                result.regrouped = self._regroup()
            still = set()   # files where something is still out of date
            for stage in self.stages:
                if stage.name in stale:
                    still |= {v.id for v in self.pending(stage)}
            result.done = sum(1 for v in ids if v not in still)
            result.left_for_next_run = overflow + sum(
                1 for v in ids if v in still and v not in failed_ids)
            status = "stopped" if result.stopped else "done"
        except BaseException as e:
            status, error = ("stopped" if isinstance(e, KeyboardInterrupt) else "failed"), repr(e)
            raise
        finally:
            self._finish_job(job_id, result, status, error)
        return result
