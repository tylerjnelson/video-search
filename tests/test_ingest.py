import json
import os
import shutil
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import pytest

from videosearch import db
from videosearch.config import ensure_folders, load_config
from videosearch.ingest import Ingest, ProbeStage, Stage
from videosearch.inbox import scan_inbox
from videosearch.probe import ProbeError, parse_probe

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def make_video(path: Path, seconds: float = 1.0, color: str = "red", rate: int = 10) -> Path:
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", f"color=c={color}:s=64x48:r={rate}:d={seconds}",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
            str(path),
        ],
        check=True,
    )
    return path


@pytest.fixture(scope="session")
def media(tmp_path_factory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("media")
    return {
        "red": make_video(d / "red.mp4", color="red"),
        "blue": make_video(d / "blue.mp4", seconds=2, color="blue"),
    }


@pytest.fixture
def env(config_file: Path):
    cfg = load_config(config_file)
    ensure_folders(cfg)
    con = db.connect(cfg.folders.db_path)
    yield cfg, con
    con.close()


def drop(src: Path, inbox: Path, name: str | None = None, age: float = 3600) -> Path:
    """Copy a file into the inbox with an old modified time (a finished copy)."""
    dest = inbox / (name or src.name)
    shutil.copyfile(src, dest)
    t = time.time() - age
    os.utime(dest, (t, t))
    return dest


def videos(con):
    return [dict(r) for r in con.execute("SELECT * FROM videos ORDER BY id")]


def test_new_file_is_probed_and_moved(env, media):
    cfg, con = env
    name = "-odd ‘name’ 🎬.mp4"  # leading dash, curly quotes, emoji
    drop(media["blue"], cfg.folders.inbox, name)

    r = Ingest(cfg, con).run()

    assert (r.new, r.done, r.failed) == (1, 1, 0)
    assert not (cfg.folders.inbox / name).exists()
    assert (cfg.folders.library / name).exists()
    (v,) = videos(con)
    assert v["status"] == "done"
    assert v["path"] == str(cfg.folders.library / name)
    assert v["orig_name"] == name
    assert v["duration"] == pytest.approx(2.0, abs=0.1)
    assert (v["width"], v["height"], v["vcodec"], v["acodec"]) == (64, 48, "h264", "aac")
    assert v["fps"] == pytest.approx(10)
    assert v["pipeline_version"]
    probe_json = cfg.folders.sidecars / v["sha256"] / "probe.json"
    assert json.loads(probe_json.read_text())["format"]
    stages = con.execute("SELECT stage FROM video_stages WHERE video_id=?", (v["id"],)).fetchall()
    assert sorted(s[0] for s in stages) == ["actions", "audio", "caption", "characters", "embed", "names", "ocr", "preview",
                                             "probe", "segment", "subjects", "thumbs", "transcribe", "translate"]
    clips = con.execute("SELECT idx, start_s, end_s FROM clips WHERE video_id=?", (v["id"],))
    assert [tuple(c) for c in clips] == [(0, 0.0, pytest.approx(2.0, abs=0.1))]
    job = con.execute("SELECT * FROM jobs").fetchone()
    assert job["status"] == "done" and json.loads(job["counts"])["done"] == 1


def test_rerun_does_nothing(env, media):
    cfg, con = env
    drop(media["red"], cfg.folders.inbox)
    Ingest(cfg, con).run()
    before = videos(con)
    r = Ingest(cfg, con).run()
    assert (r.new, r.resumed, r.duplicates, r.done) == (0, 0, 0, 0)
    assert videos(con) == before


def test_duplicate_is_recorded_and_moved_with_suffix(env, media):
    cfg, con = env
    drop(media["red"], cfg.folders.inbox, "a.mp4")
    Ingest(cfg, con).run()
    drop(media["red"], cfg.folders.inbox, "a.mp4")  # same name and content
    drop(media["red"], cfg.folders.inbox, "b.mp4")  # same content, new name

    r = Ingest(cfg, con).run()

    assert (r.new, r.duplicates) == (0, 2)
    orig, d1, d2 = videos(con)
    assert d1["status"] == d2["status"] == "duplicate"
    assert d1["duplicate_of"] == d2["duplicate_of"] == orig["id"]
    names = sorted(p.name for p in cfg.folders.library.iterdir())
    assert names == ["a (2).mp4", "a.mp4", "b.mp4"]
    assert list(cfg.folders.inbox.glob("*.mp4")) == []


def test_same_name_different_video_is_kept_as_new(env, media, tmp_path):
    """A new video whose file name is already taken in the library is a separate video:
    indexed on its own, moved in under a numbered name, and the existing file untouched."""
    cfg, con = env
    green = make_video(tmp_path / "green.mp4", seconds=3, color="green")
    drop(media["red"], cfg.folders.inbox, "a.mp4")
    Ingest(cfg, con).run()
    first = cfg.folders.library / "a.mp4"
    first_bytes = first.read_bytes()

    drop(media["blue"], cfg.folders.inbox, "a.mp4")   # same name, other content
    r = Ingest(cfg, con).run()
    assert (r.new, r.duplicates, r.done, r.failed) == (1, 0, 1, 0)
    drop(green, cfg.folders.inbox, "a.mp4")           # and once more
    r = Ingest(cfg, con).run()
    assert (r.new, r.duplicates, r.done, r.failed) == (1, 0, 1, 0)

    assert first.read_bytes() == first_bytes
    lib = cfg.folders.library
    assert sorted(p.name for p in lib.iterdir() if p.is_file()) == \
        ["a (2).mp4", "a (3).mp4", "a.mp4"]
    assert (lib / "a (2).mp4").read_bytes() == media["blue"].read_bytes()
    assert (lib / "a (3).mp4").read_bytes() == green.read_bytes()
    rows = videos(con)
    assert [v["status"] for v in rows] == ["done", "done", "done"]
    assert all(v["duplicate_of"] is None for v in rows)
    assert len({v["sha256"] for v in rows}) == 3
    assert [Path(v["path"]).name for v in rows] == ["a.mp4", "a (2).mp4", "a (3).mp4"]
    assert list(cfg.folders.inbox.glob("*.mp4")) == []


def test_two_copies_in_one_batch(env, media):
    cfg, con = env
    drop(media["red"], cfg.folders.inbox, "x1.mp4")
    drop(media["red"], cfg.folders.inbox, "x2.mp4")
    r = Ingest(cfg, con).run()
    assert (r.new, r.duplicates, r.done) == (1, 1, 1)
    assert [v["status"] for v in videos(con)] == ["done", "duplicate"]


def test_recent_file_waits(env, media):
    cfg, con = env
    cfg = replace(cfg, ingest=replace(cfg.ingest, stable_seconds=120))
    drop(media["red"], cfg.folders.inbox, "fresh.mp4", age=5)
    r = Ingest(cfg, con).run()
    assert (r.waiting, r.new) == (1, 0)
    assert (cfg.folders.inbox / "fresh.mp4").exists()


def test_scan_ignores_non_videos_and_subfolders(tmp_path: Path):
    for name in ("a.mp4", "b.MKV", "notes.txt", ".hidden.mp4", "~$temp.mp4"):
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "_failed").mkdir()
    (tmp_path / "_failed" / "c.mp4").write_bytes(b"x")
    scan = scan_inbox(tmp_path, stable_seconds=0, now=time.time() + 1)
    assert [p.name for p in scan.ready] == ["a.mp4", "b.MKV"]


def test_broken_file_goes_to_failed_with_log(env):
    cfg, con = env
    bad = cfg.folders.inbox / "broken.mp4"
    bad.write_bytes(b"not a video at all")
    os.utime(bad, (0, 0))

    r = Ingest(cfg, con).run()

    assert (r.failed, r.done) == (1, 0)
    assert (cfg.folders.failed / "broken.mp4").exists()
    log_text = (cfg.folders.failed / "broken.mp4.log").read_text()
    assert "stage: probe" in log_text
    (v,) = videos(con)
    assert v["status"] == "failed" and v["error"].startswith("probe:")
    assert v["path"] == str(cfg.folders.failed / "broken.mp4")


def test_failed_file_put_back_is_retried(env, media):
    cfg, con = env

    class Flaky(Stage):
        name, version = "flaky", "1"
        fail = True

        def run(self, con, video):
            if Flaky.fail:
                raise RuntimeError("boom")

    stages = [ProbeStage(), Flaky()]
    drop(media["red"], cfg.folders.inbox, "f.mp4")
    assert Ingest(cfg, con, stages).run().failed == 1

    failed_path = cfg.folders.failed / "f.mp4"
    drop(failed_path, cfg.folders.inbox, "f.mp4")
    failed_path.unlink()
    Flaky.fail = False
    r = Ingest(cfg, con, stages).run()
    assert (r.new, r.done) == (1, 1)
    (v,) = videos(con)
    assert v["status"] == "done" and v["error"] is None


def test_interrupted_run_resumes_remaining_stages(env, media):
    cfg, con = env
    calls = []

    class Second(Stage):
        name, version = "second", "1"
        stop = True

        def run(self, con, video):
            if Second.stop:
                raise KeyboardInterrupt  # simulate Ctrl-C mid-stage
            calls.append(video.path.name)

    stages = [ProbeStage(), Second()]
    drop(media["red"], cfg.folders.inbox, "r.mp4")
    with pytest.raises(KeyboardInterrupt):
        Ingest(cfg, con, stages).run()
    assert (cfg.folders.inbox / "r.mp4").exists()  # still in the inbox
    assert con.execute("SELECT status FROM jobs").fetchone()[0] == "stopped"

    Second.stop = False
    probe_calls = []
    orig_run = ProbeStage.run
    ProbeStage.run = lambda self, c, v: probe_calls.append(v) or orig_run(self, c, v)
    try:
        r = Ingest(cfg, con, stages).run()
    finally:
        ProbeStage.run = orig_run
    assert (r.resumed, r.new, r.done) == (1, 0, 1)
    assert probe_calls == []  # probe was already done, not repeated
    assert calls == ["r.mp4"]
    assert (cfg.folders.library / "r.mp4").exists()


def test_file_renamed_between_runs_resumes(env, media):
    cfg, con = env

    class Stop(Stage):
        name, version = "stop", "1"
        stop = True

        def run(self, con, video):
            if Stop.stop:
                raise KeyboardInterrupt

    drop(media["red"], cfg.folders.inbox, "old.mp4")
    with pytest.raises(KeyboardInterrupt):
        Ingest(cfg, con, [ProbeStage(), Stop()]).run()
    (cfg.folders.inbox / "old.mp4").rename(cfg.folders.inbox / "new.mp4")
    Stop.stop = False
    r = Ingest(cfg, con, [ProbeStage(), Stop()]).run()
    assert (r.resumed, r.done) == (1, 1)
    (v,) = videos(con)
    assert v["orig_name"] == "new.mp4" and v["path"].endswith("library/new.mp4")


def test_limit(env, media):
    cfg, con = env
    drop(media["red"], cfg.folders.inbox, "1.mp4")
    drop(media["blue"], cfg.folders.inbox, "2.mp4")
    r = Ingest(cfg, con).run(limit=1)
    assert (r.done, r.left_for_next_run) == (1, 1)
    assert [p.name for p in cfg.folders.inbox.glob("*.mp4")] == ["2.mp4"]


def test_parse_probe_rotation_and_errors():
    base = {"format": {"duration": "3.5"}}
    rotated = {
        **base,
        "streams": [{
            "codec_type": "video", "codec_name": "h264", "width": 1920, "height": 1080,
            "avg_frame_rate": "30000/1001", "side_data_list": [{"rotation": -90}],
        }],
    }
    info = parse_probe(rotated)
    assert (info.width, info.height) == (1080, 1920)
    assert info.fps == pytest.approx(29.97, abs=0.01)
    assert info.acodec is None

    cover_art_only = {**base, "streams": [
        {"codec_type": "audio", "codec_name": "mp3"},
        {"codec_type": "video", "codec_name": "mjpeg", "disposition": {"attached_pic": 1}},
    ]}
    with pytest.raises(ProbeError, match="no video stream"):
        parse_probe(cover_art_only)


# ------------------------------------------------------------------ arrival checks

def make_long_video(path: Path, faststart: bool) -> Path:
    args = ["-movflags", "+faststart"] if faststart else []
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=64x48:r=10:d=6",
                    "-c:v", "libx264", "-g", "5", "-pix_fmt", "yuv420p", *args, str(path)], check=True)
    return path


def test_a_file_still_being_written_is_not_ready(tmp_path):
    from videosearch.inbox import arrived

    f = make_long_video(tmp_path / "growing.mp4", faststart=True)
    calls = []

    def writer_keeps_going(seconds):
        calls.append(seconds)
        with f.open("ab") as out:
            out.write(b"\0" * 10)

    ready, waiting = arrived([f], stable_seconds=10, sleep=writer_keeps_going, check=lambda p: None)
    assert (ready, waiting) == ([], [f]) and calls == [2.0]
    assert arrived([f], stable_seconds=0, sleep=writer_keeps_going) == ([f], [])   # checks off


def test_incomplete_copies_and_downloads_are_found(tmp_path):
    from videosearch.inbox import incomplete

    whole = make_long_video(tmp_path / "whole.mp4", faststart=False)
    assert incomplete(whole) is None
    # moov at the end, file cut short: ffprobe can't read it yet
    cut = tmp_path / "cut.mp4"
    cut.write_bytes(whole.read_bytes()[: whole.stat().st_size // 2])
    assert "not readable" in incomplete(cut)
    # full size allocated up front (as a Windows copy does), second half not written yet
    fast = make_long_video(tmp_path / "fast.mp4", faststart=True)
    data = bytearray(fast.read_bytes())
    half = len(data) // 2
    data[half:] = bytes(len(data) - half)
    unfilled = tmp_path / "unfilled.mp4"
    unfilled.write_bytes(bytes(data))
    assert "stops at" in incomplete(unfilled)


def test_an_incomplete_file_waits_while_recent_and_goes_ahead_when_old(env, monkeypatch):
    import videosearch.inbox as inbox

    monkeypatch.setattr(inbox, "SETTLE_SECONDS", 0)
    cfg, con = env
    cfg = replace(cfg, ingest=replace(cfg.ingest, stable_seconds=10))
    bad = cfg.folders.inbox / "arriving.mp4"
    bad.write_bytes(b"not a video yet")
    t = time.time() - 60                          # past stable_seconds, inside the grace time
    os.utime(bad, (t, t))
    r = Ingest(cfg, con).run()
    assert (r.waiting, r.new, r.failed) == (1, 0, 0) and bad.exists()

    t = time.time() - inbox.ARRIVING_GRACE_S - 60  # unchanged for long: a damaged file
    os.utime(bad, (t, t))
    r = Ingest(cfg, con).run()
    assert (r.waiting, r.failed) == (0, 1)
    assert (cfg.folders.inbox / "_failed" / "arriving.mp4").exists()
