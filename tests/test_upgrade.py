"""The upgrade path: out-of-date counts, `Ingest.upgrade`, the `upgrade` command and the removed
`--skip-captions` option."""

import shutil
import time

import pytest

from videosearch import db
from videosearch.cli import main
from videosearch.config import ensure_folders, load_config
from videosearch.ingest import Ingest, StopSignal, default_stages, out_of_date
from test_caption import drop, make_video

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")

ALL_STAGES = ["probe", "transcribe", "segment", "translate", "ocr", "thumbs", "audio", "caption", "embed"]


@pytest.fixture
def env(config_file):
    cfg = load_config(config_file)
    ensure_folders(cfg)
    con = db.connect(cfg.folders.db_path)
    yield cfg, con
    con.close()


@pytest.fixture
def library(env, tmp_path):
    """Three ingested files, then made to look like a library from before the new pipeline:
    old caption and audio versions, an embedding from an older text format."""
    cfg, con = env
    for color in ("red", "blue", "green"):
        drop(make_video(tmp_path / f"{color}.mp4", colors=(color,)), cfg.folders.inbox)
    assert Ingest(cfg, con).run().done == 3
    return cfg, con


def age(con, stage, ids=None):
    where = "" if ids is None else f" AND video_id IN ({','.join(map(str, ids))})"
    con.execute(f"UPDATE video_stages SET version='old' WHERE stage=?{where}", (stage,))


def video_ids(con):
    return [r[0] for r in con.execute("SELECT id FROM videos ORDER BY id")]


def stage_calls(monkeypatch):
    """Order in which stages are loaded."""
    order = []
    for stage in default_stages():
        cls = type(stage)
        orig = cls.load

        def load(self, _orig=orig, _name=stage.name):
            order.append(_name)
            return _orig(self)

        monkeypatch.setattr(cls, "load", load)
    return order


# ------------------------------------------------------------------ out of date

def test_nothing_is_out_of_date_after_a_full_ingest(library):
    _, con = library
    assert out_of_date(con) == {"transcribe": [], "translate": [], "audio": [], "caption": [], "names": [], "subjects": [], "actions": [], "characters": [], "embed": [], "preview": []}


def test_out_of_date_counts_cascade_into_embed(library):
    _, con = library
    a, b, c = video_ids(con)
    age(con, "audio", [a])
    age(con, "caption", [b])
    con.execute("DELETE FROM video_stages WHERE stage='embed' AND video_id=?", (c,))
    stale = out_of_date(con)
    assert stale == {"transcribe": [], "translate": [], "audio": [a], "caption": [b], "names": [], "subjects": [], "actions": [a], "characters": [], "embed": [a, b, c], "preview": []}   # old inputs make embed stale
    assert list(stale) == ["transcribe", "translate", "audio", "caption", "names", "subjects", "actions", "characters", "embed", "preview"]


def test_duplicates_and_unfinished_files_are_not_counted(library):
    cfg, con = library
    con.execute("UPDATE videos SET status='processing' WHERE id=1")
    con.execute("UPDATE videos SET status='duplicate', duplicate_of=2 WHERE id=3")
    age(con, "audio")
    assert out_of_date(con)["audio"] == [2]


# ------------------------------------------------------------------ Ingest.upgrade

def test_upgrade_runs_audio_caption_embed_in_order(library, monkeypatch, fake_captioner, fake_embedder,
                                                   fake_tagger):
    cfg, con = library
    ids = video_ids(con)
    age(con, "audio")
    age(con, "caption")
    con.execute("UPDATE clips SET caption='old'")
    con.execute("UPDATE videos SET pipeline_version='stale'")
    fake_captioner.calls.clear(); fake_embedder.calls.clear(); fake_tagger.calls.clear()
    order = stage_calls(monkeypatch)

    r = Ingest(cfg, con).upgrade()

    assert order == ["audio", "caption", "actions", "embed"]                  # one model load per stage
    assert (r.done, r.failed, r.missing, r.left_for_next_run, r.stopped) == (3, 0, 0, 0, None)
    assert r.stages == {"audio": 3, "caption": 3, "actions": 3, "embed": 3}
    assert len(fake_captioner.calls) == 3 and len(fake_embedder.calls) == 3
    assert {c for (c,) in con.execute("SELECT caption FROM clips")} == {fake_captioner.text}
    assert {x[0] for x in con.execute("SELECT version FROM video_stages WHERE stage='caption'")} == {"3"}
    assert out_of_date(con) == {"transcribe": [], "translate": [], "audio": [], "caption": [], "names": [], "subjects": [], "actions": [], "characters": [], "embed": [], "preview": []}
    # files stay in the library and carry the current pipeline version
    assert len(list(cfg.folders.library.glob("*.mp4"))) == 3
    from videosearch.ingest import pipeline_version
    assert {v for (v,) in con.execute("SELECT pipeline_version FROM videos")} == \
        {pipeline_version(default_stages())}
    job = con.execute("SELECT kind, status, counts FROM jobs ORDER BY id DESC LIMIT 1").fetchone()
    assert (job["kind"], job["status"]) == ("upgrade", "done") and '"embed_done": 3' in job["counts"]
    assert ids == video_ids(con)

    again = Ingest(cfg, con).upgrade()                              # nothing left
    assert (again.done, again.stages) == (0, {})


def test_upgrade_only_runs_the_stages_that_are_out_of_date(library, monkeypatch, fake_captioner,
                                                           fake_embedder, fake_tagger):
    cfg, con = library
    age(con, "caption")
    fake_captioner.calls.clear(); fake_embedder.calls.clear(); fake_tagger.calls.clear()
    order = stage_calls(monkeypatch)

    r = Ingest(cfg, con).upgrade()

    assert order == ["caption", "embed"] and fake_tagger.calls == []
    assert r.stages == {"caption": 3, "embed": 3} and r.done == 3


def test_upgrade_limit_takes_the_first_files_for_every_stage(library, fake_captioner, fake_embedder):
    cfg, con = library
    age(con, "caption")
    fake_captioner.calls.clear(); fake_embedder.calls.clear()

    r = Ingest(cfg, con).upgrade(limit=2)

    assert (r.done, r.left_for_next_run) == (2, 1)
    assert r.stages == {"caption": 2, "embed": 2}
    first, second, third = video_ids(con)
    assert out_of_date(con) == {"transcribe": [], "translate": [], "audio": [], "caption": [third], "names": [], "subjects": [], "actions": [], "characters": [], "embed": [third], "preview": []}
    assert Ingest(cfg, con).upgrade(limit=2).done == 1
    assert out_of_date(con) == {"transcribe": [], "translate": [], "audio": [], "caption": [], "names": [], "subjects": [], "actions": [], "characters": [], "embed": [], "preview": []}


def test_upgrade_failure_skips_the_later_stages_of_that_file(library, fake_captioner, fake_embedder,
                                                             caplog):
    cfg, con = library
    age(con, "caption")
    calls = []
    orig = fake_captioner.caption

    def flaky(images, fps, prompt=None, max_new_tokens=None):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("model fell over")
        return orig(images, fps)

    fake_captioner.caption = flaky
    fake_embedder.calls.clear()
    r = Ingest(cfg, con).upgrade()

    assert (r.done, r.failed) == (2, 1) and len(r.failures) == 1
    assert r.stages == {"caption": 2, "embed": 2} and len(fake_embedder.calls) == 2
    assert "model fell over" in caplog.text
    assert len(out_of_date(con)["embed"]) == 1                      # tried again next time
    fake_captioner.caption = orig
    assert Ingest(cfg, con).upgrade().done == 1


def test_upgrade_counts_a_missing_file_once(library):
    cfg, con = library
    age(con, "audio")
    age(con, "caption")
    first = con.execute("SELECT orig_name FROM videos ORDER BY id").fetchone()[0]
    (cfg.folders.library / first).unlink()
    r = Ingest(cfg, con).upgrade()
    assert (r.done, r.missing, r.failed) == (2, 1, 0)
    assert r.stages == {"audio": 2, "caption": 2, "actions": 2, "embed": 2}


def test_upgrade_stops_on_a_time_limit_or_a_stop_request(library, fake_captioner):
    cfg, con = library
    age(con, "caption")
    r = Ingest(cfg, con, stop=StopSignal(deadline=time.time() - 1)).upgrade()
    assert (r.stopped, r.done, r.left_for_next_run, r.stages) == ("time limit", 0, 3, {})
    assert con.execute("SELECT status FROM jobs ORDER BY id DESC LIMIT 1").fetchone()[0] == "stopped"

    stop = StopSignal()
    orig = fake_captioner.caption

    def caption_then_stop(images, fps, prompt=None, max_new_tokens=None):
        stop.requested = True
        return orig(images, fps)

    fake_captioner.caption = caption_then_stop
    r = Ingest(cfg, con, stop=stop).upgrade()
    # the stop lands after the first file's caption: its embedding is not started either
    assert r.stopped == "interrupted" and r.stages == {"caption": 1} and r.done == 0
    assert r.left_for_next_run == 3
    fake_captioner.caption = orig
    assert Ingest(cfg, con).upgrade().done == 3


def test_progress_reports_each_stage(library):
    cfg, con = library
    age(con, "audio")
    events = []
    Ingest(cfg, con, progress=events.append).upgrade()
    assert [e["stage"] for e in events if e["done"] == 0 and e["file"] is None] == ["audio", "actions", "embed"]
    assert {"stage": "embed", "done": 3, "total": 3, "file": None} in events


# ------------------------------------------------------------------ CLI

def test_cli_upgrade_and_status(library, config_file, capsys, fake_captioner):
    cfg, con = library
    age(con, "caption")
    age(con, "audio", [1])
    assert main(["-c", str(config_file), "status"]) == 0
    assert "out of date (videos): transcribe 0, translate 0, audio 1, caption 3, names 0, subjects 0, actions 1, characters 0, embed 3, preview 0; 3 file(s) in all (run `videosearch upgrade`)" \
        in capsys.readouterr().out

    assert main(["-c", str(config_file), "upgrade", "--limit", "1"]) == 0
    out = capsys.readouterr().out
    assert "upgraded 1 file(s) (audio 1, caption 1, actions 1, embed 1), failed 0" in out
    assert "left for next run 2" in out

    assert main(["-c", str(config_file), "upgrade"]) == 0
    assert "upgraded 2 file(s) (caption 2, embed 2), failed 0" in capsys.readouterr().out
    assert main(["-c", str(config_file), "status"]) == 0
    assert "out of date" not in capsys.readouterr().out
    assert main(["-c", str(config_file), "upgrade"]) == 0
    assert "upgraded 0 file(s) (nothing to do)" in capsys.readouterr().out


def test_cli_upgrade_until_and_failure_exit_code(library, config_file, capsys, monkeypatch, fake_captioner):
    from videosearch import cli

    cfg, con = library
    age(con, "caption")
    real = cli.parse_until
    monkeypatch.setattr(cli, "parse_until", lambda v: time.time() - 1)
    assert main(["-c", str(config_file), "upgrade", "--until", "00:00"]) == 0
    assert "stopped early (time limit)" in capsys.readouterr().out
    monkeypatch.setattr(cli, "parse_until", real)

    def broken(images, fps, prompt=None, max_new_tokens=None):
        raise RuntimeError("model fell over")

    fake_captioner.caption = broken
    assert main(["-c", str(config_file), "upgrade"]) == 1
    assert "failed 3" in capsys.readouterr().out


def test_cli_upgrade_takes_the_job_lock(library, config_file, capsys):
    from videosearch.joblock import JobLock

    cfg, _ = library
    lock = JobLock(cfg.folders.data)
    lock.acquire("ingest")
    try:
        assert main(["-c", str(config_file), "upgrade"]) == 3
    finally:
        lock.release()
    assert "already running" in capsys.readouterr().err
    assert main(["-c", str(config_file), "upgrade"]) == 0          # released again


def test_skip_captions_is_gone(config_file, capsys):
    with pytest.raises(SystemExit) as e:
        main(["-c", str(config_file), "ingest", "--skip-captions"])
    assert e.value.code == 2
    assert "unrecognized arguments: --skip-captions" in capsys.readouterr().err
    with pytest.raises(TypeError):
        Ingest(None, None, skip_optional=True)


def test_old_library_without_translations_is_out_of_date_and_upgrade_adds_them(
        library, monkeypatch, fake_embedder, fake_translator):
    cfg, con = library
    con.execute("DELETE FROM video_stages WHERE stage IN ('translate', 'embed')")   # ingested before
    con.execute("UPDATE videos SET pipeline_version='old'")
    ids = video_ids(con)
    assert out_of_date(con) == {"transcribe": [], "translate": ids, "audio": [], "caption": [], "names": [], "subjects": [], "actions": [], "characters": [], "embed": ids, "preview": []}
    order = stage_calls(monkeypatch)

    r = Ingest(cfg, con).upgrade()

    assert order == ["translate", "embed"]
    assert r.stages == {"translate": 3, "embed": 3} and r.done == 3
    assert fake_translator.loads == 0                            # nothing here needs the model
    assert out_of_date(con) == {"transcribe": [], "translate": [], "audio": [], "caption": [], "names": [], "subjects": [], "actions": [], "characters": [], "embed": [], "preview": []}
    from videosearch.ingest import pipeline_version
    assert {v for (v,) in con.execute("SELECT pipeline_version FROM videos")} == \
        {pipeline_version(default_stages())}


def test_redoing_translate_redoes_embed_only(library):
    _, con = library
    age(con, "translate", [1])
    assert out_of_date(con) == {"transcribe": [], "translate": [1], "audio": [], "caption": [], "names": [], "subjects": [], "actions": [], "characters": [], "embed": [1], "preview": []}
