import json
import logging
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from videosearch import caption, db, frames
from videosearch.cli import main
from videosearch.config import ensure_folders, load_config
from videosearch.ingest import CaptionStage, Ingest, ThumbStage, Video, default_stages, pipeline_version

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def make_video(path: Path, colors=("red",), seconds=1.0, size="64x48") -> Path:
    """One `seconds`-long segment per colour, joined in order."""
    inputs, labels = [], ""
    for i, c in enumerate(colors):
        inputs += ["-f", "lavfi", "-i", f"color=c={c}:s={size}:r=10:d={seconds}"]
        labels += f"[{i}:v]"
    subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex",
                    f"{labels}concat=n={len(colors)}:v=1:a=0", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def is_red(img):  # BGR
    return img[..., 2].mean() > 200 and img[..., 0].mean() < 50


# ------------------------------------------------------------------ frames

def test_split_bmps():
    def bmp(payload: bytes) -> bytes:
        return b"BM" + (6 + len(payload)).to_bytes(4, "little") + payload

    assert frames.split_bmps(bmp(b"ab") + bmp(b"cdef")) == [bmp(b"ab"), bmp(b"cdef")]
    assert frames.split_bmps(b"") == []
    with pytest.raises(ValueError):
        frames.split_bmps(b"XX0000")


def test_clip_frames_are_evenly_spaced_up_to_the_end(tmp_path):
    video = make_video(tmp_path / "rb.mp4", colors=("red", "blue"))
    imgs = frames.clip_frames(video, 0.0, 2.0, 4, 768)
    assert len(imgs) == 4
    assert [is_red(i) for i in imgs] == [True, True, False, False]
    assert len(frames.clip_frames(video, 0.0, 2.0, 32, 768)) == 32  # clip ends at end of file
    assert [is_red(i) for i in frames.clip_frames(video, 1.0, 2.0, 2, 768)] == [False, False]
    assert frames.clip_frames(video, 1.0, 1.0, 4, 768) == []


def test_clip_frames_downscale(tmp_path):
    video = make_video(tmp_path / "big.mp4", size="1600x900")
    (img,) = frames.clip_frames(video, 0.0, 1.0, 1, 768)
    assert img.shape == (432, 768, 3)


def test_save_thumb(tmp_path):
    import cv2

    frames.save_thumb(np.zeros((900, 1600, 3), np.uint8), tmp_path / "t" / "0.jpg")
    assert cv2.imread(str(tmp_path / "t" / "0.jpg")).shape == (270, 480, 3)


def test_caption_clip_passes_frames_and_fps(tmp_path, fake_captioner):
    video = make_video(tmp_path / "r.mp4", seconds=2)
    assert caption.caption_clip(fake_captioner, video, 0.0, 2.0) == fake_captioner.text
    assert fake_captioner.calls == [(caption.FRAMES, pytest.approx(caption.FRAMES / 2.0))]


# ------------------------------------------------------------------ stages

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


def test_ingest_writes_thumbs_and_captions(env, tmp_path, fake_captioner):
    cfg, con = env
    drop(make_video(tmp_path / "v.mp4", seconds=2), cfg.folders.inbox)

    assert Ingest(cfg, con).run().done == 1

    sha = con.execute("SELECT sha256 FROM videos").fetchone()[0]
    clip = con.execute("SELECT thumb_path, caption FROM clips").fetchone()
    assert clip["thumb_path"] == "thumbs/0.jpg"
    assert (cfg.folders.sidecars / sha / "thumbs" / "0.jpg").exists()
    assert clip["caption"] == fake_captioner.text
    out = json.loads((cfg.folders.sidecars / sha / "captions.json").read_text())
    assert out["model"] == caption.MODEL and out["clips"] == {"0": fake_captioner.text}
    assert len(fake_captioner.calls) == 1


def test_skip_captions_then_backfill(env, tmp_path, fake_captioner, config_file, capsys):
    cfg, con = env
    drop(make_video(tmp_path / "v.mp4"), cfg.folders.inbox)

    assert Ingest(cfg, con, skip_optional=True).run().done == 1
    assert "caption" not in stage_names(con) and "thumbs" in stage_names(con)
    assert con.execute("SELECT caption FROM clips").fetchone()[0] is None
    assert fake_captioner.calls == []
    # Captions are not part of the pipeline version, so skipping them changes nothing there.
    assert con.execute("SELECT pipeline_version FROM videos").fetchone()[0] == \
        pipeline_version(default_stages())

    assert main(["-c", str(config_file), "status"]) == 0
    assert "captions missing: 1 video(s)" in capsys.readouterr().out

    r = Ingest(cfg, con).backfill("caption")
    assert (r.done, r.failed, r.missing) == (1, 0, 0)
    assert con.execute("SELECT caption FROM clips").fetchone()[0] == fake_captioner.text
    assert "caption" in stage_names(con)
    assert (cfg.folders.library / "v.mp4").exists()  # stays in the library

    assert Ingest(cfg, con).backfill("caption").done == 0  # nothing left
    assert main(["-c", str(config_file), "status"]) == 0
    assert "captions missing" not in capsys.readouterr().out


def test_backfill_limit_missing_and_failure(env, tmp_path, fake_captioner, caplog):
    cfg, con = env
    for color in ("red", "blue", "green"):
        drop(make_video(tmp_path / f"{color}.mp4", colors=(color,)), cfg.folders.inbox)
    assert Ingest(cfg, con, skip_optional=True).run().done == 3

    first = con.execute("SELECT orig_name FROM videos ORDER BY id").fetchone()[0]
    (cfg.folders.library / first).rename(tmp_path / "moved-away.mp4")
    r = Ingest(cfg, con).backfill("caption", limit=2)
    assert (r.done, r.missing, r.left_for_next_run) == (1, 1, 1)

    def broken(images, fps):
        raise RuntimeError("model fell over")

    fake_captioner.caption = broken
    with caplog.at_level(logging.ERROR):
        r = Ingest(cfg, con).backfill("caption")
    assert (r.done, r.failed, r.missing) == (0, 1, 1)
    (last,) = r.failures
    assert "model fell over" in caplog.text
    assert (cfg.folders.library / last).exists()  # never moved on failure
    status = con.execute("SELECT status FROM videos WHERE orig_name=?", (last,)).fetchone()[0]
    assert status == "done"


def test_backfill_only_for_optional_stages(env):
    cfg, con = env
    with pytest.raises(ValueError):
        Ingest(cfg, con).backfill("ocr")


def test_thumb_stage_drops_thumbnails_of_removed_clips(env, tmp_path):
    cfg, con = env
    drop(make_video(tmp_path / "v.mp4"), cfg.folders.inbox)
    Ingest(cfg, con, skip_optional=True).run()
    row = con.execute("SELECT id, path, sha256 FROM videos").fetchone()
    video = Video(row["id"], Path(row["path"]), row["sha256"], cfg.folders.sidecars / row["sha256"])
    stale = video.sidecars / "thumbs" / "3.jpg"
    stale.write_bytes(b"old")

    ThumbStage().run(con, video)

    assert not stale.exists() and (video.sidecars / "thumbs" / "0.jpg").exists()


def test_caption_stage_is_optional_and_last():
    stages = default_stages()
    assert [s.name for s in stages if s.optional] == ["caption"]
    assert isinstance(stages[-1], CaptionStage)
