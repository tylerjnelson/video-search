"""Stopping a run early: time limit (`--until`) and Ctrl-C."""

import argparse
import json
import shutil
import signal
import time
from datetime import datetime

import pytest

from test_ingest import drop, env, make_video, media  # noqa: F401  (fixtures)
from videosearch import cli
from videosearch.ingest import Ingest, ProbeStage, Stage, StopSignal

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


class Recorder(Stage):
    """Records the files it sees; can ask the run to stop after its n-th file."""

    def __init__(self, name, stop=None, stop_after=None):
        self.name, self.version = name, "1"
        self.seen = []
        self._stop, self._after = stop, stop_after

    def run(self, con, video):
        self.seen.append(video.path.name)
        if self._stop is not None and len(self.seen) == self._after:
            self._stop.requested = True  # as if Ctrl-C came in during this file


@pytest.fixture(scope="module")
def green(tmp_path_factory):
    return make_video(tmp_path_factory.mktemp("green") / "green.mp4", color="green")


@pytest.fixture
def drop_three(env, media, green):  # noqa: F811
    """Three different files in the inbox: a.mp4, b.mp4, c.mp4."""
    cfg, _ = env
    for name, src in (("a.mp4", media["red"]), ("b.mp4", media["blue"]), ("c.mp4", green)):
        drop(src, cfg.folders.inbox, name)


def job(con):
    row = con.execute("SELECT status, counts, until_time FROM jobs ORDER BY id DESC").fetchone()
    return row["status"], json.loads(row["counts"]), row["until_time"]


# ------------------------------------------------------------------ StopSignal

def test_stop_signal_reasons():
    now = [100.0]
    s = StopSignal(deadline=150, clock=lambda: now[0])
    assert s.reason() is None
    now[0] = 150
    assert s.reason() == "time limit"
    s.requested = True
    assert s.reason() == "interrupted"
    assert StopSignal().reason() is None


# ------------------------------------------------------------------ ingest

def test_stop_mid_stage_keeps_progress_and_resumes(env, drop_three):
    cfg, con = env
    stop = StopSignal()
    first, second, third = Recorder("first"), Recorder("second", stop, stop_after=2), \
        Recorder("third")

    r = Ingest(cfg, con, [ProbeStage(), first, second, third], stop=stop).run()

    # The second stage stopped after its 2nd file: nothing finished every stage.
    assert r.stopped == "interrupted"
    assert (r.new, r.done, r.unfinished, r.failed) == (3, 0, 3, 0)
    assert (len(first.seen), len(second.seen), len(third.seen)) == (3, 2, 0)
    assert sorted(p.name for p in cfg.folders.inbox.glob("*.mp4")) == ["a.mp4", "b.mp4", "c.mp4"]
    status, counts, _ = job(con)
    assert status == "stopped" and counts["stopped"] == "interrupted"

    first2, second2, third2 = Recorder("first"), Recorder("second"), Recorder("third")
    r = Ingest(cfg, con, [ProbeStage(), first2, second2, third2]).run()
    assert (r.resumed, r.done, r.stopped) == (3, 3, None)
    assert first2.seen == []                 # already done, not repeated
    assert len(second2.seen) == 1            # only the file it had not reached
    assert len(third2.seen) == 3
    assert len(list(cfg.folders.library.glob("*.mp4"))) == 3


def test_files_done_before_the_stop_move_to_the_library(env, drop_three):
    cfg, con = env
    stop = StopSignal()
    # Stops after the 2nd file of the last stage: two files are complete.
    last = Recorder("last", stop, stop_after=2)

    r = Ingest(cfg, con, [ProbeStage(), last], stop=stop).run()

    assert (r.done, r.unfinished) == (2, 1)
    assert len(list(cfg.folders.library.glob("*.mp4"))) == 2
    assert len(list(cfg.folders.inbox.glob("*.mp4"))) == 1


def test_deadline_already_passed_touches_nothing(env, drop_three):
    cfg, con = env
    stop = StopSignal(deadline=time.time() - 1)

    r = Ingest(cfg, con, stop=stop).run(limit=2)

    assert r.stopped == "time limit"
    assert (r.new, r.done, r.left_for_next_run) == (0, 0, 3)
    assert con.execute("SELECT COUNT(*) FROM videos").fetchone()[0] == 0
    status, _, until = job(con)
    assert status == "stopped" and until.endswith("Z")


def test_deadline_passing_mid_run(env, drop_three):
    cfg, con = env
    now = [0.0]
    stop = StopSignal(deadline=10, clock=lambda: now[0])

    class Slow(Recorder):
        def run(self, con, video):
            super().run(con, video)
            now[0] += 6  # each file takes 6 "seconds"

    slow = Slow("slow")
    r = Ingest(cfg, con, [ProbeStage(), slow], stop=stop).run()
    assert r.stopped == "time limit"
    assert len(slow.seen) == 2               # started at t=0 and t=6, not at t=12
    assert (r.done, r.unfinished) == (2, 1)


def test_stop_during_caption_stage_leaves_files_in_inbox(env, drop_three, fake_captioner):
    cfg, con = env
    stop = StopSignal()
    orig = fake_captioner.caption

    def caption_then_stop(images, fps, prompt=None, max_new_tokens=None):
        stop.requested = True
        return orig(images, fps)

    fake_captioner.caption = caption_then_stop
    r = Ingest(cfg, con, stop=stop).run()

    # the stop comes after the first caption; embedding (the last stage) never starts
    assert (r.done, r.unfinished) == (0, 3)
    assert len(list(cfg.folders.inbox.glob("*.mp4"))) == 3
    r = Ingest(cfg, con).run()
    assert (r.resumed, r.done) == (3, 3)


# ------------------------------------------------------------------ back-fill

def test_backfill_stops_and_counts_the_rest(env, drop_three, fake_captioner):
    cfg, con = env
    assert Ingest(cfg, con).run().done == 3
    con.execute("DELETE FROM video_stages WHERE stage='caption'")

    stop = StopSignal()
    orig = fake_captioner.caption

    def caption_then_stop(images, fps, prompt=None, max_new_tokens=None):
        stop.requested = True
        return orig(images, fps)

    fake_captioner.caption = caption_then_stop
    r = Ingest(cfg, con, stop=stop).backfill("caption")
    assert (r.done, r.left_for_next_run, r.stopped) == (1, 2, "interrupted")
    assert job(con)[0] == "stopped"

    fake_captioner.caption = orig
    r = Ingest(cfg, con, stop=StopSignal(deadline=time.time() - 1)).backfill("caption")
    assert (r.done, r.left_for_next_run) == (0, 2)
    assert Ingest(cfg, con).backfill("caption").done == 2


# ------------------------------------------------------------------ CLI

def test_parse_until():
    morning = datetime(2026, 3, 1, 6, 30).timestamp()
    assert datetime.fromtimestamp(cli.parse_until("07:00", morning)) == datetime(2026, 3, 1, 7, 0)
    assert datetime.fromtimestamp(cli.parse_until("6:30", morning)) == datetime(2026, 3, 2, 6, 30)
    assert datetime.fromtimestamp(cli.parse_until("01:15", morning)) == datetime(2026, 3, 2, 1, 15)
    for bad in ("7", "24:00", "07:60", "seven", "07:00:00"):
        with pytest.raises(argparse.ArgumentTypeError):
            cli.parse_until(bad, morning)


def test_first_ctrl_c_requests_stop_second_aborts(capsys):
    stop = StopSignal()
    before = signal.getsignal(signal.SIGINT)
    with cli.ctrl_c_stops(stop):
        handler = signal.getsignal(signal.SIGINT)
        handler(signal.SIGINT, None)
        assert stop.requested
        assert "stopping after the current file" in capsys.readouterr().err
        with pytest.raises(KeyboardInterrupt):
            handler(signal.SIGINT, None)
    assert signal.getsignal(signal.SIGINT) is before


def test_cli_until_and_abort(config_file, media, capsys, monkeypatch):
    from videosearch.config import load_config

    cfg = load_config(config_file)
    assert cli.main(["-c", str(config_file), "init"]) == 0
    drop(media["red"], cfg.folders.inbox, "a.mp4")
    capsys.readouterr()

    monkeypatch.setattr(cli, "parse_until", lambda v: time.time() - 1)  # already passed
    assert cli.main(["-c", str(config_file), "ingest", "--until", "00:00"]) == 0
    out = capsys.readouterr().out
    assert "stopped early (time limit)" in out and "left for next run 1" in out

    def boom(self, limit=None, now=None):
        raise KeyboardInterrupt

    monkeypatch.setattr(Ingest, "run", boom)
    assert cli.main(["-c", str(config_file), "ingest"]) == 130
    assert "aborted" in capsys.readouterr().err


def test_child_processes_do_not_get_the_terminal_ctrl_c(tmp_path, monkeypatch):
    # ffmpeg runs in its own process group, so a terminal Ctrl-C reaches only us.
    import subprocess

    from videosearch import frames, probe, transcribe

    video = make_video(tmp_path / "v.mp4")
    seen = []
    orig = subprocess.run

    def spy(*a, **kw):
        seen.append(kw.get("process_group"))
        return orig(*a, **kw)

    monkeypatch.setattr(subprocess, "run", spy)
    probe.run_ffprobe(video)
    transcribe.extract_audio(video)
    frames.extract_frame(video, 0.1, 64)
    assert len(seen) >= 3 and all(g == 0 for g in seen)
