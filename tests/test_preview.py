import sqlite3
import subprocess
from pathlib import Path

from videosearch import preview
from videosearch.ingest import PreviewStage, Video

from test_caption import make_resizing_video


def make_plain_video(path: Path) -> Path:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=red:s=64x48:r=10:d=1",
                    "-c:v", "libvpx", "-b:v", "200k", str(path)], check=True)
    return path


def frame_sizes(path: Path) -> set[tuple[int, int]]:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "frame=width,height", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True, check=True)
    return {tuple(int(x) for x in line.split(",")[:2]) for line in r.stdout.split()}


def test_preview_size_is_widest_by_tallest_and_capped():
    assert preview.preview_size({(64, 48), (10, 46), (30, 20)}) == (64, 48)
    assert preview.preview_size({(640, 2), (640, 720)}) == (640, 720)
    assert preview.preview_size({(1, 1), (255, 143)}) == (256, 144)          # even sides
    assert preview.preview_size({(3840, 1080), (100, 2160)}) == (1280, 720)  # long side capped
    assert preview.preview_size({(64, 48), (32, 10)}, rotated=True) == (48, 64)


def test_stage_writes_a_fixed_size_copy_only_when_the_size_changes(tmp_path):
    con = sqlite3.connect(":memory:")
    side = tmp_path / "side"
    side.mkdir()
    resizing = make_resizing_video(tmp_path / "resize.webm")
    assert len(preview.keyframe_sizes(resizing)) > 1
    PreviewStage().run(con, Video(1, resizing, "x", side))   # no probe.json: still works
    copy = side / "preview.mp4"
    assert frame_sizes(copy) == {(64, 48)}    # every frame letterboxed into one size
    n = len(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "frame=pts_time", "-of", "csv=p=0", str(copy)],
                           capture_output=True, text=True).stdout.split())
    assert n >= 20                             # frames kept, not dropped at each change

    plain = make_plain_video(tmp_path / "plain.webm")
    assert len(preview.keyframe_sizes(plain)) == 1
    PreviewStage().run(con, Video(1, plain, "x", side))
    assert not copy.exists()                   # a stale copy is removed


def test_a_failed_encode_leaves_no_copy(tmp_path, monkeypatch):
    con = sqlite3.connect(":memory:")
    side = tmp_path / "side"
    side.mkdir()
    resizing = make_resizing_video(tmp_path / "resize.webm")

    def broken(path, dest, size):
        raise RuntimeError("preview encode failed")

    monkeypatch.setattr(preview, "make_preview", broken)
    PreviewStage().run(con, Video(1, resizing, "x", side))   # logs, does not fail the video
    assert not (side / "preview.mp4").exists()
