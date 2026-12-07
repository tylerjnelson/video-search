import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from videosearch import db
from videosearch.config import ensure_folders, load_config
from videosearch.fsutil import write_json
from videosearch.ingest import Ingest, ProbeStage, SegmentStage, Stage
from videosearch.segment import MAX_CLIP, MIN_CLIP, OVERLAP, Clip, plan_clips, sentence_ends


def spans(clips: list[Clip]) -> list[tuple[float, float]]:
    return [(c.start, c.end) for c in clips]


# ------------------------------------------------------------------ plan_clips

def test_short_file_is_one_clip_even_with_cuts():
    assert spans(plan_clips(45.0, [10.0, 20.0])) == [(0.0, 45.0)]
    assert spans(plan_clips(60.0, [])) == [(0.0, 60.0)]


def test_long_file_splits_at_shots_with_overlap():
    clips = plan_clips(90.0, [30.0, 55.0])
    assert spans(clips) == [(0.0, 31.0), (29.0, 56.0), (54.0, 90.0)]


def test_short_shots_are_merged():
    # Shots: 0-20, 20-22 (short), 22-23 (short), 23-50, 50-88, 88-90 (short, last).
    # The two short middle shots join 0-20; the last one joins 50-88.
    clips = plan_clips(90.0, [20.0, 22.0, 23.0, 50.0, 88.0])
    assert spans(clips) == [(0.0, 24.0), (22.0, 51.0), (49.0, 90.0)]


def test_rapid_cuts_never_give_tiny_clips():
    cuts = [i * 0.8 for i in range(1, 110)]  # a cut every 0.8 s for 90 s
    clips = plan_clips(90.0, cuts)
    assert all(c.end - c.start >= MIN_CLIP for c in clips)
    assert all(c.end - c.start <= MAX_CLIP + 2 * OVERLAP for c in clips)
    assert clips[0].start == 0.0 and clips[-1].end == 90.0


def test_static_video_splits_at_sentence_end_near_target():
    # No cuts: split near 40 s, preferring a sentence end in the 30-45 s window.
    clips = plan_clips(100.0, [], sentences=[12.0, 33.5, 41.2, 58.0, 76.0, 84.0])
    assert spans(clips) == [(0.0, 42.2), (40.2, 100.0)]


def test_static_video_without_transcript_splits_on_time():
    clips = plan_clips(150.0, [])
    assert spans(clips) == [(0.0, 41.0), (39.0, 81.0), (79.0, 121.0), (119.0, 150.0)]


def test_sentence_ends_reads_transcript(tmp_path: Path):
    assert sentence_ends(tmp_path / "missing.json") == []
    t = tmp_path / "transcript.json"
    write_json(t, {"segments": [
        {"start": 0, "end": 3.0, "text": " Hello there."},
        {"start": 3, "end": 5.0, "text": " and then"},
        {"start": 5, "end": 9.0, "text": " what? "},
    ]})
    assert sentence_ends(t) == [3.0, 9.0]
    write_json(t, {"segments": [{"start": 0, "end": 4.0, "text": "no punctuation"}]})
    assert sentence_ends(t) == [4.0]


# ------------------------------------------------------------------ stage

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def make_two_shot_video(path: Path) -> Path:
    """70 s: 35 s of red then 35 s of blue (one hard cut at 35 s)."""
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "color=c=red:s=64x48:r=10:d=35",
            "-f", "lavfi", "-i", "color=c=blue:s=64x48:r=10:d=35",
            "-filter_complex", "[0:v][1:v]concat=n=2:v=1[v]", "-map", "[v]",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(path),
        ],
        check=True,
    )
    return path


@pytest.fixture
def env(config_file: Path):
    cfg = load_config(config_file)
    ensure_folders(cfg)
    con = db.connect(cfg.folders.db_path)
    yield cfg, con
    con.close()


def drop(src: Path, inbox: Path) -> Path:
    dest = inbox / src.name
    shutil.copyfile(src, dest)
    t = time.time() - 3600
    os.utime(dest, (t, t))
    return dest


@needs_ffmpeg
def test_long_video_is_split_at_the_cut(env, tmp_path_factory):
    cfg, con = env
    src = make_two_shot_video(tmp_path_factory.mktemp("seg") / "two shots.mp4")
    drop(src, cfg.folders.inbox)

    r = Ingest(cfg, con).run()

    assert (r.done, r.failed) == (1, 0)
    (sha,) = con.execute("SELECT sha256 FROM videos").fetchone()
    rows = [tuple(c) for c in con.execute("SELECT idx, start_s, end_s FROM clips ORDER BY idx")]
    assert len(rows) == 2
    (_, s0, e0), (_, s1, e1) = rows
    assert s0 == 0.0 and e1 == pytest.approx(70.0, abs=0.2)
    assert e0 == pytest.approx(36.0, abs=0.3) and s1 == pytest.approx(34.0, abs=0.3)
    sidecar = json.loads((cfg.folders.sidecars / sha / "clips.json").read_text())
    assert sidecar["method"] == "shots" and len(sidecar["clips"]) == 2
    assert sidecar["shot_cuts"] == [pytest.approx(35.0, abs=0.2)]


@needs_ffmpeg
def test_rerunning_an_earlier_stage_resets_later_ones(env, tmp_path_factory):
    """A stage that runs again clears the done markers of the stages after it."""
    cfg, con = env
    calls = []

    class After(Stage):
        name, version = "after", "1"
        stop = True

        def run(self, con, video):
            calls.append(video.id)
            if After.stop:
                raise KeyboardInterrupt

    src = make_two_shot_video(tmp_path_factory.mktemp("seg2") / "v.mp4")
    drop(src, cfg.folders.inbox)
    with pytest.raises(KeyboardInterrupt):
        Ingest(cfg, con, [ProbeStage(), SegmentStage(), After()]).run()
    # Mark "after" as done by hand, then bump the segment version: both must rerun.
    con.execute("INSERT INTO video_stages(video_id, stage, version) VALUES (1, 'after', '1')")
    seg_v2 = SegmentStage()
    seg_v2.version = "test-v2"
    After.stop = False
    calls.clear()
    r = Ingest(cfg, con, [ProbeStage(), seg_v2, After()]).run()
    assert r.done == 1
    assert calls == [1]
    rows = dict(con.execute("SELECT stage, version FROM video_stages").fetchall())
    assert rows == {"probe": "1", "segment": "test-v2", "after": "1"}
