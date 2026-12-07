import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from videosearch import db, transcribe
from videosearch.config import ensure_folders, load_config
from videosearch.ingest import Ingest

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


# ------------------------------------------------------------------ guard

def seg(text, start=0.0, end=1.0):
    return {"start": start, "end": end, "text": text, "words": []}


def test_guard_keeps_real_speech():
    assert transcribe.hallucination_reason([seg("That's not how this works.")], 0.93) is None


def test_guard_drops_low_language_confidence():
    assert "probability" in transcribe.hallucination_reason([seg("Some words here")], 0.31)


@pytest.mark.parametrize("text", ["Thank you.", " thank you!! ", "Thanks for watching!",
                                  "ご視聴ありがとうございました", "Subtitles by the Amara.org community"])
def test_guard_drops_stock_phrases(text):
    assert transcribe.hallucination_reason([seg(text), seg("you")], 0.9) == "stock phrase only"


def test_guard_keeps_stock_phrase_inside_real_speech():
    assert transcribe.hallucination_reason([seg("Thank you."), seg("Now the next part.")], 0.9) is None


def test_transcribe_discards_and_keeps_raw_text(fake_whisper):
    fake_whisper.segments = (("Thank you.", 0.0, 1.0),)
    fake_whisper.prob = 0.3
    out = transcribe.transcribe(fake_whisper, np.zeros(16000, np.float32))
    assert out["language"] == transcribe.UNKNOWN and out["segments"] == []
    assert out["discarded"]["text"] == "Thank you."


def test_transcribe_skips_empty_audio(fake_whisper):
    out = transcribe.transcribe(fake_whisper, np.zeros(10, np.float32))
    assert out["segments"] == [] and fake_whisper.calls == 0


def test_clip_text_uses_word_midpoints():
    t = {"segments": [
        {"start": 0, "end": 4, "text": "one two three four", "words": [
            {"start": 0, "end": 1, "word": " one"}, {"start": 1, "end": 2, "word": " two"},
            {"start": 2, "end": 3, "word": " three"}, {"start": 3, "end": 4, "word": " four"},
        ]},
        {"start": 10, "end": 12, "text": "later", "words": []},
    ]}
    assert transcribe.clip_text(t, 0, 2.2) == "one two"
    assert transcribe.clip_text(t, 1.8, 20) == "three four later"
    assert transcribe.clip_text({}, 0, 5) == ""


# ------------------------------------------------------------------ audio + stage

def make_video(path: Path, audio: bool = True) -> Path:
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=red:s=64x48:r=10:d=2"]
    if audio:
        cmd += ["-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, check=True)
    return path


@pytest.fixture
def env(config_file: Path):
    cfg = load_config(config_file)
    ensure_folders(cfg)
    con = db.connect(cfg.folders.db_path)
    yield cfg, con
    con.close()


def drop(src: Path, inbox: Path) -> None:
    dest = inbox / src.name
    shutil.copyfile(src, dest)
    t = time.time() - 3600
    os.utime(dest, (t, t))


@needs_ffmpeg
def test_extract_audio_is_16k_mono(tmp_path):
    audio = transcribe.extract_audio(make_video(tmp_path / "a.mp4"))
    assert audio.dtype == np.float32
    assert abs(len(audio) - 2 * transcribe.SAMPLE_RATE) < 0.1 * transcribe.SAMPLE_RATE
    assert 0.1 < np.abs(audio).max() <= 1.0


@needs_ffmpeg
def test_stage_writes_transcript_language_and_clip_text(env, tmp_path, fake_whisper):
    cfg, con = env
    drop(make_video(tmp_path / "talk.mp4"), cfg.folders.inbox)

    assert Ingest(cfg, con).run().done == 1

    v = con.execute("SELECT sha256, speech_lang, speech_lang_prob FROM videos").fetchone()
    assert (v["speech_lang"], v["speech_lang_prob"]) == ("en", 0.95)
    t = json.loads((cfg.folders.sidecars / v["sha256"] / "transcript.json").read_text())
    assert t["model"] == transcribe.MODEL and t["segments"][0]["text"] == "Hello there."
    assert [w["word"] for w in t["segments"][0]["words"]] == [" Hello", " there."]
    assert con.execute("SELECT transcript FROM clips").fetchone()[0] == "Hello there."


@needs_ffmpeg
def test_silent_file_has_unknown_language(env, tmp_path, fake_whisper):
    cfg, con = env
    drop(make_video(tmp_path / "mute.mp4", audio=False), cfg.folders.inbox)

    assert Ingest(cfg, con).run().done == 1

    assert fake_whisper.calls == 0
    v = con.execute("SELECT sha256, speech_lang FROM videos").fetchone()
    assert v["speech_lang"] == transcribe.UNKNOWN
    t = json.loads((cfg.folders.sidecars / v["sha256"] / "transcript.json").read_text())
    assert t["no_audio"] is True and t["segments"] == []


# ------------------------------------------------------------------ translation

def test_translated_clips_split_by_midpoint_and_drop_stock_phrases():
    segments = [
        {"start": 0.0, "end": 2.0, "text": "First sentence."},
        {"start": 3.5, "end": 5.5, "text": "Second one."},      # midpoint 4.5: second clip
        {"start": 6.0, "end": 7.0, "text": "Thank you."},         # stock phrase: dropped
        {"start": 8.0, "end": 9.0, "text": "Last words."},
    ]
    clips = [(0, 0.0, 4.0), (1, 4.0, 8.0), (2, 8.0, 12.0)]
    assert transcribe.translated_clips(segments, clips) == {
        0: "First sentence.", 1: "Second one.", 2: "Last words."}
    assert transcribe.translated_clips([], clips) == {0: "", 1: "", 2: ""}


def test_translate_forces_the_language_and_uses_the_translate_task(fake_translator):
    out = transcribe.translate(fake_translator, np.zeros(16000, np.float32), "de")
    assert out == [{"start": 0.0, "end": 0.8, "text": "Hello there."}]
    assert fake_translator.calls == [{
        "task": "translate", "language": "de", "beam_size": 5, "vad_filter": False,
        "condition_on_previous_text": False}]


@needs_ffmpeg
def test_translate_stage_for_non_english_speech(env, tmp_path, fake_whisper, fake_translator):
    cfg, con = env
    fake_whisper.language = "de"
    fake_translator.segments = (("Hello there, my friend.", 0.0, 0.8),)
    drop(make_video(tmp_path / "talk.mp4"), cfg.folders.inbox)

    assert Ingest(cfg, con).run().done == 1

    assert fake_translator.loads == 1 and len(fake_translator.calls) == 1
    assert fake_translator.calls[0]["language"] == "de"
    assert con.execute("SELECT translation FROM clips").fetchone()[0] == "Hello there, my friend."
    sha = con.execute("SELECT sha256 FROM videos").fetchone()[0]
    t = json.loads((cfg.folders.sidecars / sha / "translation.json").read_text())
    assert (t["version"], t["model"], t["language"]) == ("1", "large-v3", "de")
    assert t["clips"] == {"0": "Hello there, my friend."}
    assert t["segments"] == [{"start": 0.0, "end": 0.8, "text": "Hello there, my friend."}]
    # not in the keyword index
    assert con.execute("SELECT COUNT(*) FROM clips_fts WHERE clips_fts MATCH 'friend'").fetchone()[0] == 0


@needs_ffmpeg
def test_translate_stage_skips_english_and_silent_videos_without_loading_the_model(
        env, tmp_path, fake_whisper, fake_translator):
    cfg, con = env
    drop(make_video(tmp_path / "talk.mp4"), cfg.folders.inbox)               # English speech
    drop(make_video(tmp_path / "mute.mp4", audio=False), cfg.folders.inbox)  # no speech

    assert Ingest(cfg, con).run().done == 2

    assert fake_translator.loads == 0 and fake_translator.calls == []
    assert {t for (t,) in con.execute("SELECT translation FROM clips")} == {None}
    for sha, in con.execute("SELECT sha256 FROM videos").fetchall():
        t = json.loads((cfg.folders.sidecars / sha / "translation.json").read_text())
        assert t["segments"] == [] and set(t["clips"].values()) == {""}
