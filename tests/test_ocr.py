import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from videosearch import db, ocr
from videosearch.config import ensure_folders, load_config
from videosearch.ingest import Ingest
from videosearch.ocr import Line
from videosearch.ocr import Reader as RealReader  # conftest swaps ocr.Reader for a fake

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def line(text, score=0.99):
    return Line(text, score, [[0, 0], [1, 0], [1, 1], [0, 1]])


# ------------------------------------------------------------------ keyframes

def test_keyframe_times():
    assert ocr.keyframe_times(0, 5) == [1.25, 3.75]
    assert len(ocr.keyframe_times(10, 45)) == 3
    assert len(ocr.keyframe_times(0, 60)) == 4
    t = ocr.keyframe_times(100, 130)
    assert all(100 < x < 130 for x in t) and t == sorted(t)


def make_video(path: Path, seconds=2, color="red") -> Path:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"color=c={color}:s=64x48:r=10:d={seconds}",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


@needs_ffmpeg
def test_extract_frame(tmp_path):
    video = make_video(tmp_path / "v.mp4")
    img = ocr.extract_frame(video, 1.0)
    assert img.shape == (48, 64, 3)
    assert img[..., 2].mean() > 200 and img[..., 0].mean() < 50  # red in BGR
    assert ocr.extract_frame(video, 30.0) is None  # past the end


def test_same_frame():
    a = np.full((90, 160, 3), 100, np.uint8)
    b = a.copy()
    b[0, 0] = 0  # tiny change
    c = a.copy()
    c[:45] = 250  # big change
    assert ocr.same_frame(a, b) and not ocr.same_frame(a, c)


# ------------------------------------------------------------------ text helpers

def test_dedupe():
    lines = [line("Hello there!"), line("hello there"), line("Second line"),
             line("Second lin", 0.9), line("This is the full caption"), line("full caption"),
             line("Thjs is the full caption", 0.6)]
    assert [l.text for l in ocr.dedupe(lines)] == ["Hello there!", "Second line",
                                                   "This is the full caption"]


def test_dedupe_keeps_longer_and_better_reading():
    out = ocr.dedupe([line("caption", 0.99), line("the whole caption", 0.95),
                      line("Bad readinq here", 0.7), line("Bad reading here", 0.98)])
    assert [l.text for l in out] == ["the whole caption", "Bad reading here"]


def test_strip_watermarks():
    assert ocr.strip_watermarks("TikTok @some.user_1") == ""
    assert ocr.strip_watermarks("Youtube/channel words here") == "/channel words here"
    assert ocr.strip_watermarks("see www.example.com or example.net now") == "see or now"


def test_text_language():
    en = ocr.text_language(["When the meeting could have been an email",
                            "and everyone knows it"])
    assert en["language"] == "en" and en["prob"] >= ocr.MIN_LANG_CONF
    assert ocr.text_language(["Когда пятница наконец-то наступила"])["language"] == "ru"
    # Short in characters but a full sentence: Hangul and kana/Han count more.
    assert ocr.text_language(["오늘 날씨가 정말 좋네요", "같이 산책 갈래요"])["language"] == "ko"
    assert ocr.text_language(["今日はとても暑いですね"])["language"] == "ja"
    short = ocr.text_language(["Blue Kettle"])
    assert short["language"] == ocr.UNKNOWN and short["letters"] < ocr.MIN_LANG_LETTERS
    assert ocr.text_language(["TikTok", "@someone_with_a_long_handle"])["language"] == ocr.UNKNOWN


def test_script_share_and_quality():
    assert ocr.script_share("Привет, мир", "CYRILLIC") == 1.0
    assert ocr.script_share("Hello", "CYRILLIC") == 0.0
    assert ocr.quality("abcdefghij", 0.9, ratio=10) == pytest.approx(0.9)
    assert ocr.quality("  - ", 0.9, ratio=10) == 0.0


# ------------------------------------------------------------------ script re-run logic

class FakeEngine:
    """Detection returns two boxes; each model returns fixed readings."""

    READINGS = {
        None: [("Hello world, this is text", 0.99), ("  - ", 0.9)],
        "cyrillic": [("Неllо wоrld", 0.5), ("Когда пятница наконец-то наступила", 0.98)],
    }

    def __init__(self, script=None):
        self.script = script
        self.batches = []

    def __call__(self, img, **kwargs):
        boxes = np.array([[[0, 0], [400, 0], [400, 30], [0, 30]],
                          [[0, 50], [400, 50], [400, 80], [0, 80]]], np.float32)
        return NS(boxes=boxes)

    def recognize_txt(self, crops):
        self.batches.append(len(crops))
        default = self.READINGS[None]
        out = self.READINGS.get(self.script)
        if self.script is None:
            pairs = default[:len(crops)]
        elif out is None:
            pairs = [("Latin looking junk", 0.95)] * len(crops)  # no letters of its script
        else:
            pairs = out[-len(crops):]
        return NS(txts=tuple(t for t, _ in pairs), scores=tuple(s for _, s in pairs))


@pytest.fixture
def fake_engines(monkeypatch):
    made = {}

    def make(script=None):
        made[script] = FakeEngine(script)
        return made[script]

    monkeypatch.setattr(ocr, "_engine", make)
    return made


def test_unread_box_is_reread_with_the_matching_script(fake_engines):
    reader = RealReader()
    img = np.zeros((100, 420, 3), np.uint8)
    lines = reader.read(img)
    assert [(l.text, l.script) for l in lines] == [
        ("Hello world, this is text", ocr.DEFAULT_SCRIPT),
        ("Когда пятница наконец-то наступила", "cyrillic"),
    ]
    assert reader.found == ["cyrillic"]
    assert set(fake_engines) == {None, *ocr.SCRIPTS}  # first frame tried every script
    assert fake_engines["arabic"].batches == [1]  # only the unsure box


def test_scan_budget_then_only_found_scripts(fake_engines):
    reader = RealReader()
    img = np.zeros((100, 420, 3), np.uint8)
    for _ in range(ocr.MAX_SCANS + 2):
        reader.read(img)
    assert len(fake_engines["arabic"].batches) == ocr.MAX_SCANS
    assert len(fake_engines["cyrillic"].batches) == ocr.MAX_SCANS + 2
    reader.start_file()
    assert reader.found == [] and reader.scans == 0


def test_no_script_found_keeps_default_and_drops_junk(fake_engines, monkeypatch):
    monkeypatch.setitem(FakeEngine.READINGS, "cyrillic", None)
    lines = RealReader().read(np.zeros((100, 420, 3), np.uint8))
    assert [l.text for l in lines] == ["Hello world, this is text"]


# ------------------------------------------------------------------ real models (optional)

FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
MODELS = Path(__import__("rapidocr").__file__).parent / "models"


def render(text: str) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (640, 200), (90, 120, 150))
    ImageDraw.Draw(img).text((320, 100), text, font=ImageFont.truetype(str(FONT), 32),
                             fill="white", stroke_width=3, stroke_fill="black", anchor="mm")
    return np.array(img)[:, :, ::-1].copy()


@pytest.mark.skipif(not FONT.exists() or not (MODELS / "PP-OCRv6_det_small.onnx").exists(),
                    reason="needs DejaVu fonts and the downloaded OCR models")
def test_real_reader_reads_english():
    lines = RealReader().read(render("When the meeting could be an email"))
    assert [l.script for l in lines] == [ocr.DEFAULT_SCRIPT]
    assert "meeting could be" in lines[0].text


@pytest.mark.skipif(not FONT.exists() or not (MODELS / "cyrillic_PP-OCRv5_rec_mobile.onnx").exists(),
                    reason="needs DejaVu fonts and the downloaded Cyrillic OCR model")
def test_real_reader_rereads_cyrillic():
    reader = RealReader()
    lines = reader.read(render("Когда пятница наступила"))
    assert reader.found == ["cyrillic"]
    assert "пятница" in lines[0].text


# ------------------------------------------------------------------ stage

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
def test_stage_writes_ocr_text_and_language(env, tmp_path, fake_reader):
    cfg, con = env
    drop(make_video(tmp_path / "caption.mp4"), cfg.folders.inbox)

    assert Ingest(cfg, con).run().done == 1

    v = con.execute("SELECT sha256, text_lang FROM videos").fetchone()
    assert v["text_lang"] == "en"
    out = json.loads((cfg.folders.sidecars / v["sha256"] / "ocr.json").read_text())
    assert [f["same_as"] for f in out["frames"]] == [None, 0]  # still image: read once
    assert fake_reader.calls == 1
    assert out["clip_text"] == {"0": "When the meeting could have been an email"}
    assert con.execute("SELECT ocr_text FROM clips").fetchone()[0] == out["clip_text"]["0"]


@needs_ffmpeg
def test_stage_without_text_has_unknown_language(env, tmp_path, fake_reader):
    cfg, con = env
    fake_reader.texts = ()
    drop(make_video(tmp_path / "plain.mp4"), cfg.folders.inbox)

    assert Ingest(cfg, con).run().done == 1

    assert con.execute("SELECT text_lang FROM videos").fetchone()[0] == ocr.UNKNOWN
    assert con.execute("SELECT ocr_text FROM clips").fetchone()[0] == ""
