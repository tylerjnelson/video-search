import json
import shutil

import numpy as np
import pytest

from videosearch import audio
from videosearch.cli import main
from videosearch.ingest import AudioStage, Ingest, default_stages, pipeline_version
from test_ingest import drop, env, make_video  # noqa: F401  (env is a fixture)

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def words(text, start=0.0, step=0.25, dur=0.2):
    """Whisper-style word entries, one every `step` seconds."""
    return [{"start": start + i * step, "end": start + i * step + dur, "word": " " + w}
            for i, w in enumerate(text.split())]


# ------------------------------------------------------------------ speech rate

def test_rate_cjk_counts_characters_not_words():
    ws = [{"start": i * 0.2, "end": i * 0.2 + 0.2, "word": w}
          for i, w in enumerate(["今日", "は", "、", "いい", "天気", "です", "ね", "。"])]
    assert audio.count_units([w["word"] for w in ws], "ja") == 10     # punctuation is not counted
    r = speech_rate_for(ws, "ja")
    assert r["unit"] == "chars" and r["units"] == 10


def speech_rate_for(ws, lang):
    return audio.speech_rate(ws, lang)


def test_rate_words_for_other_languages_and_pieces_join():
    assert audio.count_units([" Hello", " world", ",", " it's", " fine", "."], "en") == 4
    assert audio.count_units([" Hel", "lo", " there"], "en") == 2     # sub-word pieces make one word
    assert audio.count_units([" 3", " apples"], "en") == 2


def test_rate_labels_by_family():
    # 15 words in 3.0 s speech = 5 w/s: very fast English; 15 characters in 3.0 s = 5 chars/s: normal Japanese
    en = audio.speech_rate(words("one two three four five six seven eight nine ten eleven twelve "
                                 "thirteen fourteen fifteen", step=0.2, dur=0.2), "en")
    assert en["rate"] == pytest.approx(5.0, abs=0.1) and en["label"] == "very fast"
    ja = [{"start": i * 0.2, "end": i * 0.2 + 0.2, "word": "あ"} for i in range(15)]
    r = audio.speech_rate(ja, "ja")
    assert r["rate"] == pytest.approx(5.0, abs=0.1) and r["label"] == "normal"
    assert audio.rate_label(7.0, "cjk") == "fast" and audio.rate_label(8.5, "cjk") == "very fast"
    assert audio.rate_label(3.0, "cjk") == "slow"
    assert audio.rate_label(1.0, "other") == "slow" and audio.rate_label(2.5, "other") == "normal"
    assert audio.rate_label(3.5, "other") == "fast"


def test_rate_covers_only_time_with_speech():
    # two bursts of 6 words in 1.7 s each, 10 s apart: pauses do not count
    ws = words("a b c d e f", 0.0, 0.3, 0.2) + words("g h i j k l", 10.0, 0.3, 0.2)
    r = audio.speech_rate(ws, "en")
    assert r["covered_s"] == pytest.approx(3.4, abs=0.01)      # two runs of 1.7 s
    assert r["rate"] == pytest.approx(3.53, abs=0.01) and r["label"] == "fast"


def test_rate_needs_enough_speech():
    assert audio.speech_rate(words("hi there"), "en")["label"] is None        # 2 words
    assert audio.speech_rate(words("one two three", dur=0.1, step=0.1), "en")["rate"] is None  # 0.3 s


def test_short_speech_gets_no_rate():
    # 5 words (under MIN_UNITS) stretched over 4 s would read as "slow"
    stretched = words("no no no no no", 0.0, 0.8, 0.8)
    assert audio.speech_rate(stretched, "en")["rate"] is None
    # 8 words in 2.4 s: enough words, but under MIN_SPEECH_S of speech
    quick = words("a b c d e f g h", 0.0, 0.3, 0.3)
    assert audio.speech_rate(quick, "en")["label"] is None
    # 6 drawn-out words over 4.6 s: a rate, but never "slow" with so few words
    drawn = words("tweet tweet tweet oh no yes", 0.0, 0.8, 0.8)
    r = audio.speech_rate(drawn, "en")
    assert r["rate"] == pytest.approx(1.25, abs=0.05) and r["label"] is None
    # enough words and time: slow is possible
    slow = words("one two three four five six seven eight nine ten", 0.0, 0.8, 0.5)
    assert audio.speech_rate(slow, "en")["label"] == "slow"


def test_clip_words_by_midpoint():
    tr = {"segments": [{"start": 0, "end": 4, "text": "x", "words": words("a b c d", 0.0, 1.0, 0.8)}]}
    assert [w["word"].strip() for w in audio.clip_words(tr, 1.0, 3.0)] == ["b", "c"]
    assert audio.clip_words({}, 0, 5) == []


def test_language_names():
    assert audio.language_name("ja") == "Japanese" and audio.language_name("EN") == "English"
    assert audio.language_name("unknown") is None and audio.language_name(None) is None
    assert audio.language_name("xx") == "xx"


# ------------------------------------------------------------------ loudness

EBUR = """\
[Parsed_ebur128_0 @ 0x1] t: 0.0999375  TARGET:-23 LUFS    M:-120.7 S:-120.7     I: -70.0 LUFS       LRA:   0.0 LU
[Parsed_ebur128_0 @ 0x1] t: 0.399938   TARGET:-23 LUFS    M: -21.7 S:-120.7     I: -21.7 LUFS       LRA:   0.0 LU
[Parsed_ebur128_0 @ 0x1] t: 0.499938   TARGET:-23 LUFS    M:  -9.5 S:-120.7     I: -15.2 LUFS       LRA:   0.0 LU
[Parsed_ebur128_0 @ 0x1] t: 0.599938   TARGET:-23 LUFS    M: -12.0 S:-120.7     I: -15.2 LUFS       LRA:   0.0 LU
[Parsed_ebur128_0 @ 0x1] Summary:

  Integrated loudness:
    I:         -15.4 LUFS
    Threshold: -25.4 LUFS

  Loudness range:
    LRA:         6.5 LU
    Threshold: -35.4 LUFS
    LRA low:   -27.0 LUFS
    LRA high:  -20.5 LUFS
"""


def test_parse_ebur128():
    assert audio.parse_ebur128(EBUR) == {"integrated": -15.4, "lra": 6.5, "max_momentary": -9.5}


def test_parse_ebur128_silence_and_garbage():
    silent = EBUR.replace("-15.4 LUFS", "-inf LUFS")
    assert audio.parse_ebur128(silent) is None
    assert audio.parse_ebur128("nothing useful") is None
    gated = "M:-120.7 S:-120.7\nSummary:\n  I:         -70.0 LUFS\n  LRA:         0.0 LU\n"
    assert audio.parse_ebur128(gated) is None


def test_loudness_labels():
    assert audio.loudness_label(-35) == "quiet"
    assert audio.loudness_label(-22) == "normal"
    assert audio.loudness_label(-12) == "loud"


@needs_ffmpeg
def test_measure_loudness_real_ffmpeg():
    t = np.arange(16000 * 2) / 16000
    loud = audio.measure_loudness((0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32))
    quiet = audio.measure_loudness((0.01 * np.sin(2 * np.pi * 440 * t)).astype(np.float32))
    assert loud["integrated"] > quiet["integrated"] + 20
    assert audio.measure_loudness(np.zeros(100, dtype=np.float32)) is None        # too short
    assert audio.measure_loudness(np.zeros(32000, dtype=np.float32)) is None      # digital silence


# ------------------------------------------------------------------ tags

def test_select_tags_maps_thresholds_and_drops_generic():
    raw = {"Speech": 0.95, "Inside, small room": 0.8, "Laughter": 0.62, "Giggle": 0.4,
           "Shout": 0.31, "Music": 0.29, "Dog": 0.5, "Bark": 0.7, "Siren": 0.05}
    tags = audio.select_tags(raw)
    assert [(t["tag"], t["score"]) for t in tags] == [
        ("dog barking", 0.7), ("laughter", 0.62), ("shouting", 0.31)]
    assert tags[0]["label"] == "Bark"                       # the better label of the group
    assert audio.select_tags({"Speech": 0.99}) == []


def test_alarm_like_tags_need_a_higher_score():
    common = {"Laughter": 0.31, "Music": 0.3, "Crowd": 0.35, "Applause": 0.32, "Screaming": 0.3}
    assert {t["tag"] for t in audio.select_tags(common)} == {"laughter", "music", "crowd", "applause",
                                                             "screaming"}
    rare = {"Siren": 0.42, "Alarm": 0.45, "Gunshot, gunfire": 0.33, "Explosion": 0.49, "Thunder": 0.3}
    assert audio.select_tags(rare) == []
    kept = audio.select_tags({"Siren": 0.5, "Gunshot, gunfire": 0.8, "Explosion": 0.49})
    assert [t["tag"] for t in kept] == ["gunshot", "siren"]
    assert audio.RARE_THRESHOLD > audio.TAG_THRESHOLD
    assert {"siren", "explosion", "gunshot"} <= audio.RARE_WORDS and "laughter" not in audio.RARE_WORDS


def test_every_mapped_label_is_a_real_audioset_label():
    from transformers import AutoConfig

    try:
        cfg = AutoConfig.from_pretrained(audio.TAGGER_MODEL, local_files_only=True)
    except OSError:
        pytest.skip("tagger config not in the local model cache")
    labels = set(cfg.id2label.values())
    assert [l for l in audio.TAG_WORDS if l not in labels] == []


def test_windows():
    sr = audio.SAMPLE_RATE
    assert audio.windows(np.zeros(int(0.3 * sr))) == []
    assert len(audio.windows(np.zeros(int(7 * sr)))) == 1
    w = audio.windows(np.zeros(int(25 * sr)))
    assert [len(x) / sr for x in w] == [10.0, 10.0, 5.0]
    assert len(audio.windows(np.zeros(int(20.5 * sr)))) == 2          # 0.5 s tail dropped
    assert len(audio.windows(np.zeros(int(0.8 * sr)))) == 1           # a short clip is kept whole


# ------------------------------------------------------------------ notes

def test_notes_string():
    fast = {"label": "fast"}
    tags = [{"tag": "laughter", "score": 0.6}, {"tag": "music", "score": 0.5}]
    assert audio.build_notes("Japanese", fast, "loud", True, tags[:1]) == \
        "fast, excited speech in Japanese; loud; laughter"
    assert audio.build_notes("English", {"label": "normal"}, "normal", False, []) == "speech in English"
    assert audio.build_notes("English", {"label": None}, None, True, []) == "excited speech in English"
    assert audio.build_notes("Japanese", {"kind": "singing", "label": None}, "loud", False,
                             [{"tag": "singing"}, {"tag": "music"}]) == "singing in Japanese; loud; music"
    assert audio.build_notes(None, {"label": "slow"}, "quiet", False, tags) == \
        "slow speech; quiet; laughter; music"
    assert audio.build_notes(None, None, "normal", False, []) == ""
    assert audio.build_notes(None, None, "loud", False, tags[1:]) == "loud; music"


def test_sung_vocals_versus_speech():
    assert audio.is_sung({"Music": 0.94, "Pop music": 0.2})                    # a song: no speech label
    assert audio.is_sung({"Singing": 0.7, "Speech": 0.2})
    assert audio.is_sung({"Music": 0.8, "Speech": 0.3})
    assert not audio.is_sung({"Music": 0.8, "Speech": 0.7})                    # voice over music
    assert not audio.is_sung({"Music": 0.92, "Speech": 0.86})                  # commentary with music
    assert not audio.is_sung({"Music": 0.5})                                   # too weak
    assert not audio.is_sung({"Speech": 0.9}) and not audio.is_sung({})


def test_sung_lyrics_are_singing_not_speech(fake_tagger):
    tr = {"segments": [{"start": 0, "end": 4, "text": "x", "words": [
        {"start": i * 0.3, "end": i * 0.3 + 0.3, "word": " la"} for i in range(13)]}]}
    fake_tagger.raw = {"Music": 0.94, "Singing": 0.4}
    loud = lambda s: {"integrated": -12.0, "lra": 3.0, "max_momentary": -8.0}
    out = audio.analyse_clip(fake_tagger, np.zeros(16000 * 4, dtype=np.float32), tr, "ja", 0.0, 4.0,
                             loudness=loud)
    assert out["speech"]["kind"] == "singing" and out["speech"]["rate"] is None
    assert out["speech"]["label"] is None and out["energetic"] is False
    assert out["notes"] == "singing in Japanese; loud; music"      # no speech rate, no "excited"
    assert "speech" not in out["notes"]
    fake_tagger.raw = {"Music": 0.6, "Singing": 0.65, "Speech": 0.1}
    out = audio.analyse_clip(fake_tagger, np.zeros(16000 * 4, dtype=np.float32), tr, "en", 0.0, 4.0,
                             loudness=loud)
    assert out["notes"].startswith("singing in English") and "; singing" not in out["notes"]
    fake_tagger.raw = {"Speech": 0.9, "Music": 0.3}
    out = audio.analyse_clip(fake_tagger, np.zeros(16000 * 4, dtype=np.float32), tr, "en", 0.0, 4.0)
    assert out["speech"]["kind"] == "speech" and "speech in English" in out["notes"]
    assert "singing" not in out["notes"]


def test_energetic_heuristic():
    speech = {"label": "normal"}
    loud = {"integrated": -13.0, "max_momentary": -9.0}
    assert audio.is_energetic(speech, [], loud)
    assert not audio.is_energetic(None, [{"tag": "shouting"}], loud)         # no speech
    assert audio.is_energetic(speech, [{"tag": "screaming"}], None)
    assert not audio.is_energetic(speech, [], {"integrated": -20.0, "max_momentary": -9.0})
    assert not audio.is_energetic(speech, [], {"integrated": -13.0, "max_momentary": -14.0})
    assert audio.is_energetic({"label": "fast"}, [], {"integrated": -20.0, "max_momentary": -11.5})
    assert not audio.is_energetic({"label": "fast"}, [], {"integrated": -20.0, "max_momentary": -13.0})


def test_analyse_clip_with_fakes(fake_tagger):
    tr = {"segments": [{"start": 0, "end": 3, "text": "x", "words": [
        {"start": i / 7, "end": (i + 1) / 7, "word": "あ"} for i in range(21)]}]}
    fake_tagger.raw = {"Speech": 0.9, "Laughter": 0.7, "Siren": 0.4}      # the siren is under its threshold
    out = audio.analyse_clip(fake_tagger, np.zeros(16000 * 3, dtype=np.float32), tr, "ja", 0.0, 3.0,
                             loudness=lambda s: {"integrated": -14.0, "lra": 3.0, "max_momentary": -8.0})
    assert out["language"] == "Japanese" and out["speech"]["label"] == "fast"
    assert out["loudness"]["label"] == "loud" and out["energetic"] is True
    assert out["notes"] == "fast, excited speech in Japanese; loud; laughter"
    assert fake_tagger.calls == [48000]
    silent = audio.analyse_clip(None, None, {}, "unknown", 0.0, 3.0)
    assert silent["notes"] == "" and silent["speech"] is None and silent["tags"] == []


# ------------------------------------------------------------------ stage, back-fill

def sidecar(cfg, con, name="audio.json"):
    sha = con.execute("SELECT sha256 FROM videos").fetchone()[0]
    return cfg.folders.sidecars / sha / name


@needs_ffmpeg
def test_audio_stage_in_ingest(env, tmp_path, fake_tagger):
    cfg, con = env
    drop(make_video(tmp_path / "v.mp4", seconds=2), cfg.folders.inbox)
    assert Ingest(cfg, con).run().done == 1
    data = json.loads(sidecar(cfg, con).read_text())
    assert data["tagger"] == audio.TAGGER_MODEL and data["no_audio"] is False
    assert data["clips"]["0"]["language"] == "English" and data["clips"]["0"]["tags"][0]["tag"] == "laughter"
    assert "speech in English" in data["clips"]["0"]["notes"]
    assert fake_tagger.calls and fake_tagger.calls[0] > 16000


def test_audio_stage_without_audio_stream(env, tmp_path, fake_tagger):
    from test_caption import make_video as silent_video
    cfg, con = env
    drop(silent_video(tmp_path / "v.mp4"), cfg.folders.inbox)
    assert Ingest(cfg, con).run().done == 1
    data = json.loads(sidecar(cfg, con).read_text())
    assert data["no_audio"] is True and data["clips"]["0"]["notes"] == ""
    assert fake_tagger.calls == []


def test_stage_order_and_version():
    stages = default_stages()
    names = [s.name for s in stages]
    assert names.index("audio") > names.index("segment") and names.index("audio") > names.index("transcribe")
    audio_stage = stages[names.index("audio")]
    assert audio_stage.backfillable
    # the notes are part of the embedding text, so the stage is in pipeline_version ...
    assert pipeline_version(stages) != pipeline_version([s for s in stages if s.name != "audio"])
    # ... and redoing it redoes the embedding (only)
    assert [s.name for s in stages if "audio" in (s.needs or ())] == ["actions", "embed"]


@needs_ffmpeg
def test_backfill_audio_redoes_embed_but_not_captions(env, tmp_path, fake_embedder, fake_captioner,
                                                      fake_tagger, config_file, capsys):
    cfg, con = env
    drop(make_video(tmp_path / "v.mp4", seconds=2), cfg.folders.inbox)
    Ingest(cfg, con).run()
    # as if the file was ingested before the stage existed
    con.execute("DELETE FROM video_stages WHERE stage='audio'")
    sidecar(cfg, con).unlink()
    before_embed, before_caption = len(fake_embedder.calls), len(fake_captioner.calls)

    assert main(["-c", str(config_file), "status"]) == 0
    assert "translate 0, audio 1, caption 0, names 0, subjects 0, actions 1, characters 0, embed 1" in capsys.readouterr().out
    r = Ingest(cfg, con).backfill("audio")

    assert (r.done, r.failed) == (1, 0) and sidecar(cfg, con).exists()
    # the notes are embedded and decide the derived singing note: the embed and actions markers
    # went with the redone audio stage, captions stayed
    assert {x[0] for x in con.execute("SELECT stage FROM video_stages")} == \
        {s.name for s in default_stages()} - {"embed", "actions"}
    assert len(fake_captioner.calls) == before_caption
    assert Ingest(cfg, con).backfill("audio").done == 0                       # nothing left
    assert Ingest(cfg, con).backfill("actions").done == 1
    assert Ingest(cfg, con).backfill("embed").done == 1
    assert len(fake_embedder.calls) == before_embed + 1
    assert main(["-c", str(config_file), "status"]) == 0
    assert "out of date" not in capsys.readouterr().out


@needs_ffmpeg
def test_redoing_audio_resets_embed_but_not_caption(env, tmp_path, fake_tagger):
    cfg, con = env
    drop(make_video(tmp_path / "v.mp4", seconds=2), cfg.folders.inbox)
    Ingest(cfg, con).run()
    stage = AudioStage()
    ing = Ingest(cfg, con)
    row = con.execute("SELECT id, path, sha256 FROM videos").fetchone()
    from pathlib import Path
    from videosearch.ingest import Video
    video = Video(row["id"], Path(row["path"]), row["sha256"], cfg.folders.sidecars / row["sha256"])
    stage.load()
    assert ing._run_stage(stage, video) is None
    names = {r[0] for r in con.execute("SELECT stage FROM video_stages")}
    assert {"caption", "audio"} <= names and "embed" not in names


@needs_ffmpeg
def test_audio_cli_command(env, tmp_path, config_file, capsys):
    cfg, con = env
    drop(make_video(tmp_path / "v.mp4", seconds=2), cfg.folders.inbox)
    Ingest(cfg, con).run()
    con.execute("DELETE FROM video_stages WHERE stage='audio'")
    assert main(["-c", str(config_file), "audio"]) == 0
    assert "audio notes for 1 video(s)" in capsys.readouterr().out
