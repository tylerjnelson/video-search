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


@pytest.mark.parametrize("text", [
    "We'll be right back.", "we will be right back", "I'll be right back", "I'll see you next time!",
    "See you next time.", "We\u2019ll see you next time", "Thank you for listening.", "Intro Music",
    "outro music", "Transcription by CastingWords", "To be continued..."])
def test_guard_drops_phrases_invented_on_instrumental_music(text):
    assert transcribe.hallucination_reason([seg(text)], 0.9) == "stock phrase only"


def test_second_model_text_of_only_music_phrases_is_rejected_too(fake_whisper, fake_whisper_second):
    fake_whisper.segments = (("Intro Music", 0.0, 1.0),)
    fake_whisper_second.segments = (("We'll be right back.", 0.0, 1.0), ("To be continued", 1.0, 2.0))
    out = transcribe.transcribe_both(fake_whisper, fake_whisper_second, np.zeros(16000, np.float32))
    assert out["segments"] == [] and out["discarded"] and out["second"]["discarded"]
    assert out["second"]["segments"] == []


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


# ------------------------------------------------------------------ credit lines

@pytest.mark.parametrize("text", [
    "Subtitles by the Amara.org community", "Teksting av Zorblat Quux", "Transcription by CastingWords",
    "Translated by quux", "Intro Music", " outro music. ", "🎵", "♪ ♪", "Subtitled by zorblat"])
def test_credit_lines_are_recognised(text):
    assert transcribe.is_credit_line(text)


@pytest.mark.parametrize("text", [
    "Thank you.", "Music", "", "The subtitles by hand were slow", "La la ♪ la", "Introduction to music"])
def test_ordinary_text_is_not_a_credit_line(text):
    assert not transcribe.is_credit_line(text)


def test_credit_segment_inside_real_speech_is_dropped(fake_whisper):
    fake_whisper.segments = (("Quux quest begins.", 0.0, 1.0), ("Subtitles by the Amara.org community", 1.0, 2.0),
                             ("Thank you.", 2.0, 3.0))
    out = transcribe.transcribe(fake_whisper, np.zeros(16000, np.float32))
    assert [s["text"] for s in out["segments"]] == ["Quux quest begins.", "Thank you."]
    assert out["discarded"] is None


def test_transcript_of_credit_lines_only_is_discarded(fake_whisper):
    fake_whisper.segments = (("Intro Music", 0.0, 1.0), ("🎵", 1.0, 2.0))
    out = transcribe.transcribe(fake_whisper, np.zeros(16000, np.float32))
    assert out["segments"] == [] and out["language"] == transcribe.UNKNOWN
    assert out["discarded"]["reason"] == "credit lines only" and "Intro Music" in out["discarded"]["text"]


# ------------------------------------------------------------------ main transcript choice

def res(language="en", prob=0.9, discarded=None, segments=(seg("zorblat"),)):
    return {"language": language, "language_prob": prob, "segments": [] if discarded else list(segments),
            "discarded": discarded}


def test_large_model_is_main_by_default():
    assert transcribe.choose_main(res(), res(prob=0.99)) == (False, transcribe.MODEL)
    assert transcribe.choose_main(res(prob=0.95), res("de", 0.9))[0] is False   # languages differ, large surer
    assert transcribe.choose_main(res(prob=0.9), res("de", 0.9))[0] is False   # equal: large stays


def test_second_is_main_when_the_large_transcript_is_discarded():
    gone = res(language="unknown", prob=0.3, discarded={"reason": "x", "text": "y"})
    swap, why = transcribe.choose_main(gone, res())
    assert swap and "discarded" in why
    assert transcribe.choose_main(gone, gone)[0] is False      # both discarded: large stays
    assert transcribe.choose_main(res(), gone)[0] is False


def test_second_is_main_when_languages_differ_and_large_is_less_sure():
    swap, why = transcribe.choose_main(res("km", 0.6), res("en", 0.98))
    assert swap and "languages differ" in why and "km 0.60" in why
    assert transcribe.choose_main(res("en", 0.98), res("km", 0.6))[0] is False
    # an empty transcript has no language to compare
    assert transcribe.choose_main(res("unknown", 0.2, segments=()), res("en", 0.98))[0] is False


def test_transcribe_both_records_choice_and_second(fake_whisper, fake_whisper_second):
    fake_whisper.segments = (("zorblat quux", 0.0, 1.0),)
    fake_whisper_second.segments = (("zorblat quuz", 0.0, 1.0),)
    audio = np.zeros(16000, np.float32)
    out = transcribe.transcribe_both(fake_whisper, fake_whisper_second, audio)
    assert out["main_model"] == transcribe.MODEL and out["choice"] == transcribe.MODEL
    assert out["segments"][0]["text"] == "zorblat quux" and out["language"] == "en" and out["discarded"] is None
    assert out["second"]["model"] == transcribe.SECOND_MODEL
    assert out["second"]["segments"][0]["text"] == "zorblat quuz"
    assert set(out["second"]) == {"model", "language", "language_prob", "segments", "discarded"}

    fake_whisper_second.language, fake_whisper_second.prob = "en", 0.98
    fake_whisper.language, fake_whisper.prob = "km", 0.6     # odd language guessed by the large model
    out = transcribe.transcribe_both(fake_whisper, fake_whisper_second, audio)
    assert out["main_model"] == transcribe.SECOND_MODEL and out["language"] == "en"
    assert out["segments"][0]["text"] == "zorblat quuz" and out["second"]["model"] == transcribe.MODEL
    assert "languages differ" in out["choice"]


# ------------------------------------------------------------------ also heard

def words_seg(text, start=0.0, end=4.0):
    ws = text.split()
    step = (end - start) / len(ws)
    return {"start": start, "end": end, "text": text, "words": [
        {"start": start + i * step, "end": start + (i + 1) * step, "word": " " + w} for i, w in enumerate(ws)]}


def two(main, second, **kw):
    return {"segments": [words_seg(main, **kw)], "second": {"segments": [words_seg(second, **kw)]}}


def test_heard_text_keeps_only_words_the_main_transcript_lacks():
    t = two("the zorblat quest", "the Zorblat, quux quest quux!")
    assert transcribe.heard_text(t, 0, 10) == "quux"          # order kept, duplicates dropped


def test_heard_text_compares_whole_words_not_substrings_for_latin():
    assert transcribe.heard_text(two("other zorblat", "the zorblat"), 0, 10) == "the"


def test_heard_text_for_unspaced_scripts_uses_substrings():
    t = two("今日は会議があります", "今日 会議 夕食 あります")
    assert transcribe.heard_text(t, 0, 10) == "夕食"


def test_heard_text_uses_the_clip_span():
    t = two("one two three four", "one two three five")
    assert transcribe.heard_text(t, 0, 3) == ""
    assert transcribe.heard_text(t, 3, 4) == "five"


def test_heard_text_empty_without_a_usable_second_transcript():
    assert transcribe.heard_text({"segments": [words_seg("a b")]}, 0, 10) == ""
    assert transcribe.heard_text({"segments": [words_seg("a b")], "second": {"segments": []}}, 0, 10) == ""
    assert transcribe.heard_text(two("same words", "same words"), 0, 10) == ""


# ------------------------------------------------------------------ stages

@needs_ffmpeg
def test_segment_stage_writes_heard_and_transcript_json_has_second(env, tmp_path, fake_whisper, fake_whisper_second):
    cfg, con = env
    fake_whisper.segments = (("zorblat quest", 0.0, 0.8),)
    fake_whisper_second.segments = (("zorblat quux quest", 0.0, 0.8),)
    drop(make_video(tmp_path / "talk.mp4"), cfg.folders.inbox)

    assert Ingest(cfg, con).run().done == 1

    row = con.execute("SELECT transcript, heard FROM clips").fetchone()
    assert (row["transcript"], row["heard"]) == ("zorblat quest", "quux")
    sha = con.execute("SELECT sha256 FROM videos").fetchone()[0]
    t = json.loads((cfg.folders.sidecars / sha / "transcript.json").read_text())
    assert t["model"] == t["main_model"] == transcribe.MODEL and t["second"]["model"] == transcribe.SECOND_MODEL
    assert con.execute("SELECT COUNT(*) FROM clips_fts WHERE clips_fts MATCH 'quux'").fetchone()[0] == 1


@needs_ffmpeg
def test_old_sidecar_without_second_gives_empty_heard(env, tmp_path):
    from videosearch.ingest import SegmentStage, Video

    cfg, con = env
    vid = con.execute("INSERT INTO videos(sha256, path, orig_name, size, mtime, duration) "
                      "VALUES ('s', ?, 'v.mp4', 1, 0, 2.0)", (str(tmp_path / "v.mp4"),)).lastrowid
    side = tmp_path / "side"
    side.mkdir()
    (side / "transcript.json").write_text(json.dumps({"segments": [words_seg("old words", 0, 1)]}))
    SegmentStage().run(con, Video(vid, tmp_path / "v.mp4", "s", side))
    row = con.execute("SELECT transcript, heard FROM clips").fetchone()
    assert (row["transcript"], row["heard"]) == ("old words", "")


@needs_ffmpeg
def test_transcribe_backfill_updates_clips_in_place(env, tmp_path, fake_whisper, fake_whisper_second,
                                                    fake_translator, fake_embedder):
    from videosearch.ingest import out_of_date

    cfg, con = env
    drop(make_video(tmp_path / "talk.mp4"), cfg.folders.inbox)
    assert Ingest(cfg, con).run().done == 1
    before = [tuple(r) for r in con.execute("SELECT id, idx, start_s, end_s FROM clips")]
    # an old-style library: transcribe at version 1, one speech model, no heard text
    con.execute("UPDATE video_stages SET version='1' WHERE stage='transcribe'")
    con.execute("UPDATE clips SET transcript='old', heard=NULL")
    con.execute("UPDATE videos SET speech_lang='fr', speech_lang_prob=0.1")
    fake_whisper.segments = (("zorblat quest", 0.0, 0.8),)
    fake_whisper_second.segments = (("zorblat quux quest", 0.0, 0.8),)
    stale = out_of_date(con)
    assert stale["transcribe"] == [1] and stale["translate"] == [1] and stale["embed"] == [1]
    assert "segment" not in stale and "ocr" not in stale

    r = Ingest(cfg, con).backfill("transcribe")

    assert r.done == 1 and r.failed == 0
    assert [tuple(x) for x in con.execute("SELECT id, idx, start_s, end_s FROM clips")] == before
    row = con.execute("SELECT transcript, heard FROM clips").fetchone()
    assert (row["transcript"], row["heard"]) == ("zorblat quest", "quux")
    v = con.execute("SELECT sha256, speech_lang, speech_lang_prob, pipeline_version FROM videos").fetchone()
    assert (v["speech_lang"], v["speech_lang_prob"]) == ("en", 0.95)
    t = json.loads((cfg.folders.sidecars / v["sha256"] / "transcript.json").read_text())
    assert t["version"] == "2" and t["second"]["segments"][0]["text"] == "zorblat quux quest"
    assert con.execute("SELECT COUNT(*) FROM clips_fts WHERE clips_fts MATCH 'quux'").fetchone()[0] == 1
    # translate and embed are out of date now; the clip-building stages are not redone
    stale = out_of_date(con)
    assert stale["transcribe"] == [] and stale["translate"] == [1] and stale["embed"] == [1]
    assert {s for (s,) in con.execute("SELECT stage FROM video_stages")} >= {"segment", "ocr", "thumbs"}

    up = Ingest(cfg, con).upgrade()
    assert up.stages == {"translate": 1, "audio": 1, "actions": 1, "embed": 1} and up.done == 1
    assert [tuple(x) for x in con.execute("SELECT id, idx, start_s, end_s FROM clips")] == before


def test_word_timing_crash_falls_back_to_segment_times():
    """faster-whisper's word alignment can raise IndexError on some audio; the transcript is
    then redone without word times instead of failing the file."""
    from types import SimpleNamespace

    class AlignCrash:
        calls = []

        def transcribe(self, audio, word_timestamps, **kw):
            self.calls.append(word_timestamps)

            def segs():
                if word_timestamps:
                    raise IndexError("boolean index did not match indexed array")
                yield SimpleNamespace(start=0.0, end=2.0, text=" Hello there", words=None)

            return segs(), SimpleNamespace(language="en", language_probability=0.95)

    model = AlignCrash()
    out = transcribe.transcribe(model, np.zeros(32000, np.float32))
    assert model.calls == [True, False]
    assert out["language"] == "en"
    assert out["segments"] == [{"start": 0.0, "end": 2.0, "text": "Hello there", "words": []}]
    assert transcribe.clip_text(out, 0.0, 2.0) == "Hello there"
