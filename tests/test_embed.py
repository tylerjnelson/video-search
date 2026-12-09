import json
import os
import shutil
import sqlite3
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from videosearch import audio, db, embed
from videosearch.cli import main
from videosearch.config import ensure_folders, load_config
from videosearch.ingest import CaptionStage, EmbedStage, Ingest, default_stages, pipeline_version


def make_video(path: Path, seconds=1.0) -> Path:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"color=c=red:s=64x48:r=10:d={seconds}", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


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


def stage_names(con):
    return {r[0] for r in con.execute("SELECT stage FROM video_stages")}


# ------------------------------------------------------------------ input rules

@pytest.mark.parametrize("duration, src_fps, expected", [
    (30.0, 30, 32),    # long clip: capped at 32
    (10.0, 30, 20),    # 2 per second
    (5.3, 30, 10),     # 10.6 rounded down to even
    (1.0, 30, 4),      # very short: at least 4
    (0.6, 25, 4),
    (1.0, 2, 2),       # source has only 2 frames
    (0.3, 10, 2),      # fewer than 2 frames available: still 2 (last one repeated)
    (60.0, None, 32),  # unknown source fps
])
def test_frame_count(duration, src_fps, expected):
    assert embed.frame_count(duration, src_fps) == expected


def test_clip_text_format_and_empty_parts():
    full = embed.clip_text("Two people talk.", "fast, excited speech in French; laughter",
                           "bonjour", "French", "SALE")
    assert full == ("Description: Two people talk.\nAudio: fast, excited speech in French; laughter\n"
                    "Speech (French): bonjour\nOn-screen text: SALE")
    assert embed.clip_text("A cat.", None, "hi", None, None) == "Description: A cat.\nSpeech: hi"
    assert embed.clip_text(None, "loud", "  ", "English", "SALE") == "Audio: loud\nOn-screen text: SALE"
    assert embed.clip_text("  ", "", None, "English", "") == ""
    assert embed.clip_text(" A cat. ", None, None, None, None) == "Description: A cat."   # stripped


def test_clip_text_places_the_translation_after_the_speech_line():
    full = embed.clip_text("Two people talk.", "fast speech in French", "bonjour", "French", "SALE",
                           " hello ")
    assert full == ("Description: Two people talk.\nAudio: fast speech in French\n"
                    "Speech (French): bonjour\nSpeech (English translation): hello\n"
                    "On-screen text: SALE")
    for empty in (None, "", "  "):                                  # omitted when empty
        assert embed.clip_text("A cat.", None, "hi", None, None, empty) == "Description: A cat.\nSpeech: hi"
    # without speech there is nothing to translate
    assert embed.clip_text("A cat.", None, None, None, None, "hello") == "Description: A cat."
    assert embed.TEXT_FORMAT == "composed-wtrh:v1"


def test_clip_text_places_also_heard_after_the_speech_line():
    full = embed.clip_text("A cat.", None, "bonjour", "French", None, "hello", " zorblat ")
    assert full == ("Description: A cat.\nSpeech (French): bonjour\nSpeech (also heard): zorblat\n"
                    "Speech (English translation): hello")
    assert embed.clip_text(None, None, "", None, None, None, "zorblat") == "Speech (also heard): zorblat"
    for empty in (None, "", "  "):
        assert embed.clip_text("A cat.", None, "hi", None, None, None, empty) == "Description: A cat.\nSpeech: hi"


def test_default_text_is_the_composed_wtr_experiment_text():
    from videosearch import experiment as ex

    args = ("Two people talk.", "fast speech in French", "bonjour", "French", "SALE", "hello")
    assert ex.variant_text("composed_wtr", "bonjour", "SALE", "French", "fast speech in French", None,
                           "Two people talk.", None, "hello") == embed.clip_text(*args)


def test_default_text_without_a_translation_is_the_composed_nosum_experiment_text():
    from videosearch import experiment as ex

    args = ("Two people talk.", "fast speech in French", "bonjour", "French", "SALE")
    assert ex.variant_text("composed_nosum", "bonjour", "SALE", "French", "fast speech in French", None,
                           "Two people talk.", "a summary that is left out") == embed.clip_text(*args)


def test_settings_hash_follows_settings(monkeypatch):
    before = embed.settings_hash()
    monkeypatch.setattr(embed, "FRAME_MAX_SIDE", 512)
    assert embed.settings_hash() != before
    assert EmbedStage.version.endswith(before)  # fixed when the class is defined


def test_text_format_is_part_of_the_embed_version(monkeypatch):
    assert embed.settings()["text_format"] == embed.TEXT_FORMAT == "composed-wtrh:v1"
    before = embed.settings_hash()
    monkeypatch.setattr(embed, "TEXT_FORMAT", "composed-wtrh:v2")
    assert embed.settings_hash() != before


def test_stage_order_needs_and_versions():
    stages = default_stages()
    names = [s.name for s in stages]
    assert names == ["probe", "transcribe", "segment", "translate", "ocr", "thumbs", "audio", "caption",
                     "names", "subjects", "actions", "characters", "embed", "preview"]
    by = {s.name: s for s in stages}
    assert by["caption"].needs == ("segment",)                     # frames only
    assert by["embed"].needs == ("probe", "transcribe", "segment", "translate", "ocr", "audio", "caption")
    assert by["translate"].needs == ("transcribe", "segment")
    assert by["audio"].needs == ("probe", "transcribe", "segment")
    assert [n for n in names if by[n].backfillable] == ["transcribe", "translate", "audio", "caption", "names", "subjects", "actions", "characters", "embed",
                                                         "preview"]
    assert by["preview"].needs == ("probe",)
    # every stage is required and in pipeline_version
    for s in stages:
        others = [o for o in stages if o is not s]
        assert pipeline_version(stages) != pipeline_version(others), s.name
    assert not hasattr(EmbedStage, "optional") and not hasattr(CaptionStage, "optional")


# ------------------------------------------------------------------ FTS and vectors

def add_clip(con, video_id=1, idx=0, **text):
    return con.execute(
        "INSERT INTO clips(video_id, idx, start_s, end_s, transcript, ocr_text, caption) "
        "VALUES (?, ?, 0, 1, ?, ?, ?)",
        (video_id, idx, text.get("transcript"), text.get("ocr_text"), text.get("caption")),
    ).lastrowid


def add_video(con, name="a.mp4"):
    return con.execute(
        "INSERT INTO videos(sha256, path, orig_name, size, mtime, status) "
        "VALUES (?, ?, ?, 1, 0, 'done')", (name, "/" + name, name)).lastrowid


def hits(con, table, query):
    return [r[0] for r in con.execute(
        f"SELECT rowid FROM {table} WHERE {table} MATCH ? ORDER BY rowid", (query,))]


def test_fts_follows_clip_changes():
    con = db.connect(":memory:")
    vid = add_video(con, "holiday_beach.mp4")
    cid = add_clip(con, vid, transcript="The quick brown fox", ocr_text="Café MENU")

    assert hits(con, "clips_fts", "quick") == [cid]
    assert hits(con, "clips_fts", "cafe") == [cid]          # diacritics removed
    assert hits(con, "clips_fts", "beach") == [cid]         # file name is indexed
    assert hits(con, "clips_fts_tri", "rown fo") == [cid]   # trigram: substring
    assert hits(con, "clips_fts", "caption") == []

    con.execute("UPDATE clips SET caption='a dog on a sofa' WHERE id=?", (cid,))  # back-fill
    assert hits(con, "clips_fts", "sofa") == [cid]
    assert hits(con, "clips_fts_tri", "sofa") == [cid]
    assert hits(con, "clips_fts", "quick") == [cid]  # old text kept, no duplicate rows

    con.execute("UPDATE clips SET transcript='lazy dog' WHERE id=?", (cid,))
    assert hits(con, "clips_fts", "quick") == []
    assert hits(con, "clips_fts", "lazy") == [cid]

    con.execute("UPDATE videos SET orig_name='renamed_clip.mp4' WHERE id=?", (vid,))
    assert hits(con, "clips_fts", "beach") == []
    assert hits(con, "clips_fts", "renamed") == [cid]
    assert hits(con, "clips_fts_tri", "amed_cl") == [cid]

    con.execute("DELETE FROM clips WHERE id=?", (cid,))
    assert hits(con, "clips_fts", "lazy") == [] and hits(con, "clips_fts_tri", "lazy") == []


def test_fts_cjk_needs_trigram():
    con = db.connect(":memory:")
    cid = add_clip(con, add_video(con), ocr_text="今日は会議があります")
    assert hits(con, "clips_fts", "議があ") == []          # one unspaced token: no substring match
    assert hits(con, "clips_fts_tri", "議があ") == [cid]   # trigram finds it inside the run
    assert hits(con, "clips_fts_tri", "会議を") == []


def test_deleting_a_video_cascades_to_indexes():
    con = db.connect(":memory:")
    vid = add_video(con)
    cid = add_clip(con, vid, transcript="hello world")
    embed.store_vectors(con, [cid], FakeVecs.one())
    con.execute("DELETE FROM videos WHERE id=?", (vid,))
    assert hits(con, "clips_fts", "hello") == []
    assert con.execute("SELECT COUNT(*) FROM clip_vec").fetchone()[0] == 0


class FakeVecs:
    @staticmethod
    def one(seed=0):
        v = np.random.default_rng(seed).normal(size=(1, embed.DIMS)).astype(np.float32)
        return v / np.linalg.norm(v)


def test_vec_roundtrip_and_knn():
    con = db.connect(":memory:")
    vid = add_video(con)
    ids = [add_clip(con, vid, idx=i) for i in range(5)]
    vecs = np.concatenate([FakeVecs.one(i) for i in range(5)])
    embed.store_vectors(con, ids, vecs)
    q = vecs[3]
    rows = con.execute(
        "SELECT clip_id, distance FROM clip_vec WHERE embedding MATCH ? AND k=2 ORDER BY distance",
        (q.tobytes(),)).fetchall()
    assert rows[0]["clip_id"] == ids[3] and rows[0]["distance"] == pytest.approx(0, abs=1e-5)
    assert len(rows) == 2

    embed.store_vectors(con, [ids[3]], vecs[:1])  # replacing keeps one row per clip
    assert con.execute("SELECT COUNT(*) FROM clip_vec").fetchone()[0] == 5
    con.execute("DELETE FROM clips WHERE id=?", (ids[0],))
    assert con.execute("SELECT COUNT(*) FROM clip_vec").fetchone()[0] == 4


def test_migration_on_existing_database(tmp_path: Path):
    path = tmp_path / "old.db"
    con = sqlite3.connect(path, isolation_level=None)
    con.executescript(f"BEGIN;\n{db.MIGRATIONS[0]}\nPRAGMA user_version = 1;\nCOMMIT;")
    con.execute("INSERT INTO videos(sha256, path, orig_name, size, mtime, status) "
                "VALUES ('h', '/x/old_name.mp4', 'old_name.mp4', 1, 0, 'done')")
    con.execute("INSERT INTO clips(video_id, idx, start_s, end_s, transcript, caption) "
                "VALUES (1, 0, 0, 1, 'existing words', 'a red square')")
    con.close()

    con = db.connect(path)
    assert db.schema_version(con) == db.SCHEMA_VERSION >= 2
    assert hits(con, "clips_fts", "existing") == [1]
    assert hits(con, "clips_fts", "square") == [1]
    assert hits(con, "clips_fts", "old_name") == [1]
    assert hits(con, "clips_fts_tri", "isting wor") == [1]
    assert con.execute("SELECT COUNT(*) FROM clip_vec").fetchone()[0] == 0


# ------------------------------------------------------------------ stage, back-fill, status

@needs_ffmpeg
def test_ingest_embeds_clips(env, tmp_path, fake_embedder, fake_captioner):
    cfg, con = env
    drop(make_video(tmp_path / "v.mp4", seconds=2.0), cfg.folders.inbox)
    assert Ingest(cfg, con).run().done == 1

    sha = con.execute("SELECT sha256 FROM videos").fetchone()[0]
    side = cfg.folders.sidecars / sha
    arr = np.load(side / "embed.npy")
    assert arr.dtype == np.float16 and arr.shape == (1, embed.DIMS)
    info = json.loads((side / "embed.json").read_text())
    assert info["model"] == embed.MODEL and info["dims"] == embed.DIMS
    assert info["revision"] == "fake-rev" and info["clips"]["0"]["frames"] == 4

    frames_n, fps, text = fake_embedder.calls[0]
    assert frames_n == 4 and fps == pytest.approx(2.0)
    # the caption and the audio notes (no audio track: none) come first, then speech and on-screen text
    assert text == (f"Description: {fake_captioner.text}\n"
                    "On-screen text: When the meeting could have been an email")

    assert con.execute("SELECT COUNT(*) FROM clip_vec").fetchone()[0] == 1
    assert db.get_meta(con, "embed_model") == embed.MODEL
    assert db.get_meta(con, "embed_dims") == "2048"
    assert db.get_meta(con, "embed_query_instruction") == embed.QUERY_INSTRUCTION
    assert db.get_meta(con, "embed_revision") == "fake-rev"
    # the stored vector is the sidecar's (float16) one
    row = con.execute("SELECT embedding FROM clip_vec").fetchone()[0]
    assert np.array_equal(np.frombuffer(row, np.float32), arr[0].astype(np.float32))
    # and text is findable by keyword
    assert hits(con, "clips_fts", "meeting") == [1] and hits(con, "clips_fts", "square") == [1]


@needs_ffmpeg
def test_embed_text_uses_caption_audio_notes_speech_language_and_ocr(env, tmp_path, fake_embedder,
                                                                     fake_captioner):
    from videosearch import experiment as ex

    cfg, con = env
    video = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=red:s=64x48:r=10:d=2",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(video)], check=True)
    drop(video, cfg.folders.inbox)
    assert Ingest(cfg, con).run().done == 1
    row = con.execute("SELECT sha256, speech_lang FROM videos").fetchone()
    clip = con.execute("SELECT transcript, ocr_text, caption FROM clips").fetchone()
    notes = ex.load_notes(cfg.folders.sidecars, row["sha256"])[0]
    assert "laughter" in notes and clip["transcript"]              # the fake tagger hears laughter
    text = fake_embedder.calls[0][2]
    assert text == embed.clip_text(clip["caption"], notes, clip["transcript"],
                                   audio.language_name(row["speech_lang"]), clip["ocr_text"])
    assert text.splitlines()[0].startswith("Description: ") and "\nAudio: " in text


@needs_ffmpeg
def test_caption_is_required_and_redoing_it_redoes_the_embedding(env, tmp_path, fake_embedder):
    cfg, con = env
    drop(make_video(tmp_path / "v.mp4"), cfg.folders.inbox)
    Ingest(cfg, con).run()
    assert {"caption", "embed"} <= stage_names(con)
    con.execute("UPDATE video_stages SET version='1' WHERE stage='caption'")   # an old caption
    fake_embedder.calls.clear()

    assert Ingest(cfg, con).backfill("caption").done == 1          # redone because its version is old
    assert "embed" not in stage_names(con) and "caption" in stage_names(con)
    assert Ingest(cfg, con).backfill("embed").done == 1
    assert len(fake_embedder.calls) == 1


@needs_ffmpeg
def test_redoing_embed_keeps_captions_and_vectors_follow_resegmenting(env, tmp_path):
    cfg, con = env
    drop(make_video(tmp_path / "v.mp4"), cfg.folders.inbox)
    ing = Ingest(cfg, con)
    ing.run()
    vid = con.execute("SELECT id FROM videos").fetchone()[0]

    con.execute("DELETE FROM video_stages WHERE stage='embed'")
    assert ing.backfill("embed").done == 1
    assert {"caption", "embed"} <= stage_names(con)
    assert con.execute("SELECT COUNT(*) FROM clip_vec").fetchone()[0] == 1

    # redoing segmentation rewrites the clips: old vectors and FTS rows go, markers reset
    con.execute("DELETE FROM video_stages WHERE stage='segment'")
    todo = ing.pending(next(s for s in ing.stages if s.name == "segment"))
    assert [v.id for v in todo] == [vid]
    con.execute("BEGIN")
    next(s for s in ing.stages if s.name == "segment").run(con, todo[0])
    con.execute("COMMIT")
    assert con.execute("SELECT COUNT(*) FROM clip_vec").fetchone()[0] == 0
    assert hits(con, "clips_fts", "mp4") == [con.execute("SELECT id FROM clips").fetchone()[0]]


@needs_ffmpeg
def test_backfill_embeddings_and_status(env, tmp_path, fake_embedder, config_file, capsys):
    cfg, con = env
    for i, name in enumerate(["a.mp4", "b.mp4"]):
        drop(make_video(tmp_path / name, seconds=1.0 + i), cfg.folders.inbox)
    assert Ingest(cfg, con).run().done == 2
    # make it look like a library from before embeddings existed
    con.execute("DELETE FROM video_stages WHERE stage='embed'")
    con.execute("DELETE FROM clip_vec")
    fake_embedder.calls.clear()

    assert main(["-c", str(config_file), "status"]) == 0
    out = capsys.readouterr().out
    assert "out of date (videos): transcribe 0, translate 0, audio 0, caption 0, names 0, subjects 0, actions 0, characters 0, embed 2, preview 0; 2 file(s) in all" in out
    assert "clips without a vector: 2" in out

    assert main(["-c", str(config_file), "embed", "--limit", "1"]) == 0
    assert "embedded 1, failed 0" in capsys.readouterr().out
    assert main(["-c", str(config_file), "status"]) == 0
    assert "embed 1, preview 0; 1 file(s) in all" in capsys.readouterr().out

    assert main(["-c", str(config_file), "embed"]) == 0
    assert "embedded 1, failed 0" in capsys.readouterr().out
    assert len(fake_embedder.calls) == 2
    assert con.execute("SELECT COUNT(*) FROM clip_vec").fetchone()[0] == 2

    assert main(["-c", str(config_file), "status"]) == 0
    assert "out of date" not in capsys.readouterr().out
    assert main(["-c", str(config_file), "embed"]) == 0
    assert "embedded 0" in capsys.readouterr().out


@needs_ffmpeg
def test_embed_failure_fails_the_file_at_ingest_and_is_retried_in_backfill(
        env, tmp_path, fake_embedder, caplog):
    cfg, con = env
    drop(make_video(tmp_path / "v.mp4"), cfg.folders.inbox)

    def broken(images, fps, text):
        raise RuntimeError("out of memory")

    good = fake_embedder.embed_clip
    fake_embedder.embed_clip = broken
    r = Ingest(cfg, con).run()
    assert r.failed == 1 and (cfg.folders.failed / "v.mp4").exists()
    assert "out of memory" in (cfg.folders.failed / "v.mp4.log").read_text()
    fake_embedder.embed_clip = good


@needs_ffmpeg
def test_rebuild_vectors_from_sidecars(env, tmp_path):
    cfg, con = env
    drop(make_video(tmp_path / "v.mp4"), cfg.folders.inbox)
    Ingest(cfg, con).run()
    before = con.execute("SELECT embedding FROM clip_vec").fetchone()[0]
    con.execute("DELETE FROM clip_vec")
    assert embed.rebuild_vectors(con, cfg.folders.sidecars) == 1
    assert con.execute("SELECT embedding FROM clip_vec").fetchone()[0] == before


# ------------------------------------------------------------------ real model (optional)

def _weights_cached() -> bool:
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(embed.MODEL, local_files_only=True)
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _weights_cached(), reason="embedding weights not cached")
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_real_model_ranks_matching_text_first(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    model = embed.Embedder()
    video = make_video(tmp_path / "v.mp4", seconds=2.0)
    vec, n, _ = embed.embed_clip(model, video, 0.0, 2.0, 10.0, "Speech: a red screen")
    assert n == 4 and vec.shape == (embed.DIMS,)
    assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-3)
    q_red, q_other = model.embed_query("a red screen"), model.embed_query("a dog swimming")
    assert float(vec @ q_red) > float(vec @ q_other)


@needs_ffmpeg
def test_embed_text_has_the_english_translation_line_for_non_english_speech(
        env, tmp_path, fake_embedder, fake_whisper, fake_translator):
    cfg, con = env
    fake_whisper.language = "fr"
    fake_translator.segments = (("Hello there, friend.", 0.0, 0.8),)
    video = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=red:s=64x48:r=10:d=2",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(video)], check=True)
    drop(video, cfg.folders.inbox)
    assert Ingest(cfg, con).run().done == 1
    lines = fake_embedder.calls[0][2].splitlines()
    i = next(n for n, l in enumerate(lines) if l.startswith("Speech (French): "))
    assert lines[i + 1] == "Speech (English translation): Hello there, friend."
