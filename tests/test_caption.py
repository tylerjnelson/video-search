import json
import logging
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from videosearch import caption, db, frames, names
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


def test_stage_caption_clip_shows_eight_frames_at_max_side_640(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr("videosearch.frames.clip_frames",
                        lambda path, s, e, n, side: (seen.append((n, side)),
                                                     [np.zeros((4, 4, 3), np.uint8)] * n)[1])

    class Namer:
        def name(self, images, prompt, max_new_tokens):
            return f"{len(images)}|{prompt[:5]}|{max_new_tokens}"

    assert caption.stage_caption_clip(Namer(), tmp_path / "v.mp4", 0.0, 2.0) == "8|These|160"
    assert seen == [(8, 640)]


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
    assert out["model"] == names.NAMER_MODEL == caption.CAPTION_MODEL and out["clips"] == {"0": fake_captioner.text}
    assert len(fake_captioner.calls) == 1


def test_caption_is_required_and_part_of_the_pipeline_version(env, tmp_path, fake_captioner):
    cfg, con = env
    drop(make_video(tmp_path / "v.mp4"), cfg.folders.inbox)
    assert Ingest(cfg, con).run().done == 1
    assert {"caption", "thumbs"} <= stage_names(con)
    assert con.execute("SELECT caption FROM clips").fetchone()[0] == fake_captioner.text
    assert con.execute("SELECT pipeline_version FROM videos").fetchone()[0] == \
        pipeline_version(default_stages())
    without = [s for s in default_stages() if s.name != "caption"]
    assert pipeline_version(default_stages()) != pipeline_version(without)


def test_caption_stage_uses_the_time_ordered_prompt_and_cleans_it(env, tmp_path, fake_captioner,
                                                                  fake_namer):
    cfg, con = env
    drop(make_video(tmp_path / "v.mp4"), cfg.folders.inbox)
    fake_captioner.text = "A man waves. The transcript says hello."
    Ingest(cfg, con).run()
    # the stage asks the 8B model, with the time-ordered prompt, for eight frames
    assert fake_namer.caption_calls == [(caption.CAPTION_FRAMES, caption.CAPTION_PROMPT, 160)]
    assert con.execute("SELECT caption FROM clips").fetchone()[0] == "A man waves."
    sha = con.execute("SELECT sha256 FROM videos").fetchone()[0]
    out = json.loads((cfg.folders.sidecars / sha / "captions.json").read_text())
    assert out["prompt"] == caption.CAPTION_PROMPT and out["max_new_tokens"] == 160
    assert (out["frames"], out["frame_max_side"], out["version"]) == (8, 640, "3")
    assert out["clips"] == {"0": "A man waves."} and out["uncleaned"] == {"0": fake_captioner.text}
    assert "in time order" in caption.CAPTION_PROMPT and "first ..., then ..." in caption.CAPTION_PROMPT
    assert "people, animals or characters, what they do, the setting" in caption.CAPTION_PROMPT


def test_old_caption_version_is_redone_by_backfill_and_shown_by_status(env, tmp_path, fake_captioner,
                                                                       config_file, capsys):
    cfg, con = env
    drop(make_video(tmp_path / "v.mp4"), cfg.folders.inbox)
    Ingest(cfg, con).run()
    con.execute("UPDATE video_stages SET version='1' WHERE stage='caption'")
    con.execute("UPDATE clips SET caption='old caption'")
    fake_captioner.calls.clear()

    assert main(["-c", str(config_file), "status"]) == 0
    assert "out of date (videos): transcribe 0, translate 0, audio 0, caption 1, names 0, subjects 0, actions 0, characters 0, embed 1, preview 0; 1 file(s) in all" in capsys.readouterr().out
    r = Ingest(cfg, con).backfill("caption")
    assert (r.done, r.failed, r.missing) == (1, 0, 0)
    assert con.execute("SELECT caption FROM clips").fetchone()[0] == fake_captioner.text
    assert len(fake_captioner.calls) == 1
    assert (cfg.folders.library / "v.mp4").exists()                # stays in the library
    assert Ingest(cfg, con).backfill("caption").done == 0          # nothing left


def test_backfill_limit_missing_and_failure(env, tmp_path, fake_captioner, fake_namer, caplog):
    cfg, con = env
    for color in ("red", "blue", "green"):
        drop(make_video(tmp_path / f"{color}.mp4", colors=(color,)), cfg.folders.inbox)
    assert Ingest(cfg, con).run().done == 3
    con.execute("DELETE FROM video_stages WHERE stage='caption'")

    first = con.execute("SELECT orig_name FROM videos ORDER BY id").fetchone()[0]
    (cfg.folders.library / first).rename(tmp_path / "moved-away.mp4")
    r = Ingest(cfg, con).backfill("caption", limit=2)
    assert (r.done, r.missing, r.left_for_next_run) == (1, 1, 1)

    def broken(images, prompt=None, max_new_tokens=None):
        raise RuntimeError("model fell over")

    fake_namer.name = broken
    with caplog.at_level(logging.ERROR):
        r = Ingest(cfg, con).backfill("caption")
    assert (r.done, r.failed, r.missing) == (0, 1, 1)
    (last,) = r.failures
    assert "model fell over" in caplog.text
    assert (cfg.folders.library / last).exists()  # never moved on failure
    status = con.execute("SELECT status FROM videos WHERE orig_name=?", (last,)).fetchone()[0]
    assert status == "done"


def test_backfill_only_for_backfillable_stages(env):
    cfg, con = env
    with pytest.raises(ValueError):
        Ingest(cfg, con).backfill("ocr")


def test_thumb_stage_drops_thumbnails_of_removed_clips(env, tmp_path):
    cfg, con = env
    drop(make_video(tmp_path / "v.mp4"), cfg.folders.inbox)
    Ingest(cfg, con).run()
    row = con.execute("SELECT id, path, sha256 FROM videos").fetchone()
    video = Video(row["id"], Path(row["path"]), row["sha256"], cfg.folders.sidecars / row["sha256"])
    stale = video.sidecars / "thumbs" / "3.jpg"
    stale.write_bytes(b"old")

    ThumbStage().run(con, video)

    assert not stale.exists() and (video.sidecars / "thumbs" / "0.jpg").exists()


def test_caption_stage_comes_before_embed_and_is_required():
    stages = default_stages()
    names = [s.name for s in stages]
    assert names[-7:] == ["caption", "names", "subjects", "actions", "characters", "embed", "preview"]
    assert isinstance(stages[-7], CaptionStage)
    for later in ("subjects", "actions", "characters", "names"):    # none of them feeds the caption
        assert "caption" not in (stages[names.index(later)].needs or ())
    assert "caption" in stages[-2].needs and stages[-7].model_group == "namer"
    assert CaptionStage.backfillable and not hasattr(CaptionStage, "optional")


# ------------------------------------------------------------------ rich caption prompt

def test_rich_prompt_lists_inputs_and_sound_facts():
    from videosearch import caption as cap

    p = cap.rich_prompt("きょうはいい天気ですね", "Japanese", "SALE 50%", "fast, excited speech in Japanese; loud")
    assert "Transcript (Japanese): きょうはいい天気ですね" in p
    assert "On-screen text: SALE 50%" in p
    assert "Sound facts:\n- fast, excited speech in Japanese\n- loud" in p        # facts, not prose
    assert p.index("Transcript") < p.index("On-screen") < p.index("Sound facts") < p.index("Rules")
    for rule in ("2-3 sentences", "only what is visible", "one sentence that summarises what is said, in English",
                 "quote it briefly", "only as the sound facts say it",
                 "say nothing about how it sounds or about the mood", "Do not name people, apps, games or brands",
                 "Never mention the transcript"):
        assert rule in p


def test_rich_prompt_without_notes_says_none():
    from videosearch import caption as cap

    p = cap.rich_prompt("", None, "  ", None)
    assert "Transcript" not in p and "On-screen text" not in p
    assert "Sound facts: none" in p and "- " not in p.split("Rules:")[0]
    assert "Sound facts: none" in cap.rich_prompt("hi", None, None, "")
    assert "Transcript: hello" in cap.rich_prompt("hello", None, None, None)       # no language known


def test_rich_prompt_shortens_long_transcripts_at_a_word_boundary():
    from videosearch import caption as cap

    long = " ".join(f"word{i}" for i in range(400))
    line = next(l for l in cap.rich_prompt(long, "English", None, None).splitlines()
                if l.startswith("Transcript"))
    body = line.split("): ", 1)[1]
    assert body.endswith(" ...") and len(body) <= cap.TRANSCRIPT_MAX_CHARS + 4
    assert body[:-4].split()[-1] in {f"word{i}" for i in range(400)}
    assert len(cap.shorten("あ" * 2000, 100)) == 104 and cap.shorten("short text", 100) == "short text"


def test_clean_caption_drops_sentences_about_the_inputs():
    from videosearch import caption as cap

    text = ("Two men talk outside. The on-screen text and audio notes indicate a fast-paced chat. "
            "According to the transcript, they argue. A car passes.")
    out, dropped = cap.clean_caption(text, "")
    assert out == "Two men talk outside. A car passes." and len(dropped) == 2
    assert cap.clean_caption("A man waves.", "") == ("A man waves.", [])
    # all sentences meta: nothing would be left, so the text stays (and is still reported)
    out, dropped = cap.clean_caption("The transcript says hello.", "")
    assert out == "The transcript says hello." and dropped == ["The transcript says hello."]


def test_clean_caption_mood_only_as_the_notes_say():
    from videosearch import caption as cap

    text = "A man sits at a screen. The mood is tense and the voice is loud and forceful. It is fast-paced."
    out, dropped = cap.clean_caption(text, "")                    # empty notes: nothing about how it sounds
    assert out == "A man sits at a screen." and len(dropped) == 2
    # notes say slow and loud: pace and loudness may be stated, mood still may not
    out, dropped = cap.clean_caption("A man talks. His voice is loud. The pace is slow. The mood is tense.",
                                     "slow speech in English; loud")
    assert out == "A man talks. His voice is loud. The pace is slow." and dropped == ["The mood is tense."]
    # notes say slow: "fast-paced" contradicts them
    assert cap.clean_caption("A man talks. A fast-paced chat.", "slow speech in English")[0] == "A man talks."
    # excited is stated in the notes: energy may be mentioned
    assert cap.clean_caption("He speaks with energy.", "excited speech in English") == \
        ("He speaks with energy.", [])
    assert cap.clean_caption("A man talks. He looks surprised.", "excited speech")[0] == "A man talks."


def test_clean_caption_guessed_names():
    from videosearch import caption as cap

    text = "A chat screen shows voice messages. A WhatsApp chat is open. The player is called Kenny."
    out, dropped = cap.clean_caption(text, "speech in English", "hello Kenny 8:21 AM")
    assert out == "A chat screen shows voice messages. The player is called Kenny."
    assert dropped == ["A WhatsApp chat is open."]
    # names from the on-screen text, the language of the notes and quoted text are fine
    assert cap.clean_caption('The text reads "Hello World". He speaks Arabic.', "speech in Arabic")[1] == []
    assert cap.clean_caption("The uploader is Jamaican.", "", "my Jamaican uncle")[1] == []


def test_clean_caption_removes_loops_and_cut_off_sentences():
    from videosearch import caption as cap

    loop = ("A game is shown. The player is wearing a red shirt. The game is being played in a virtual "
            "environment. The game is being played in a virtual environment with a green field. "
            "The player is wearing a red shirt and a cap. The player is moving around the")
    out, dropped = cap.clean_caption(loop, "")
    assert out == ("A game is shown. The player is wearing a red shirt. The game is being played in a "
                   "virtual environment.")
    assert len(dropped) == 3                      # the repeat, the near repeat and the cut-off tail
    many = " ".join(f"Thing number {w} sits there." for w in ("one", "two", "three", "four", "five", "six"))
    assert len(cap.clean_caption(many, "")[0].split(". ")) <= cap.MAX_SENTENCES
    assert cap.RICH_MAX_NEW_TOKENS == 160


def test_clean_caption_rewrites_on_screen_text_instead_of_dropping():
    from videosearch import caption as cap

    out, _ = cap.clean_caption('A man waves. The on-screen text reads "SALE 50%".', "")
    assert out == 'A man waves. A caption on screen reads "SALE 50%".'
    out, _ = cap.clean_caption("A man waves with on-screen text above him.", "")
    assert out == "A man waves with text on screen above him."
    # a real leak still goes, even next to on-screen text
    out, dropped = cap.clean_caption("A man waves. The on-screen text and audio notes agree.", "")
    assert out == "A man waves." and len(dropped) == 1


def test_clean_caption_keeps_supported_words_and_removes_unsupported_clauses():
    from videosearch import caption as cap

    notes = "fast, excited speech in English; loud"
    # supported: excited -> energetic/animated, fast -> quick, loud -> shouting: kept untouched
    text = "He speaks quickly and excitedly. His animated voice is loud. A crowd cheers."
    assert cap.clean_caption(text, notes) == (text, [])
    # unsupported pieces are cut out of the sentence, the rest stays
    out, changed = cap.clean_caption("He speaks quickly and excitedly, with a surprised expression.", notes)
    assert out == "He speaks quickly and excitedly." and len(changed) == 1
    out, _ = cap.clean_caption("The man talks in a serious tone about the sale.", notes)
    assert out == "The man talks about the sale."
    out, _ = cap.clean_caption("The man talks, loud and angry.", "speech in English")
    assert out == "The man talks."
    out, _ = cap.clean_caption("The man talks and shouts.", "speech in English")      # no "loud"/"shouting" note
    assert out == "The man talks."
    out, _ = cap.clean_caption("The speaker is aggressive and fast.", "fast speech in English")
    assert out == "The speaker is fast."


def test_clean_caption_drops_sentences_that_are_only_mood():
    from videosearch import caption as cap

    out, dropped = cap.clean_caption("A man sits at a desk. The mood is tense and urgent. "
                                     "The video has a humorous, playful tone.", "excited speech")
    assert out == "A man sits at a desk." and len(dropped) == 2


def test_clean_caption_speech_summaries_survive_mood_words():
    from videosearch import caption as cap

    out, _ = cap.clean_caption('A man says the sale is amazing. The man says "buy now" with a tense voice. '
                               "The speaker discusses prices urgent and serious.", "speech in English")
    assert out.startswith('A man says the sale is amazing. The man says "buy now".')
    assert "urgent" not in out and "serious" not in out and "discusses prices" in out


def make_resizing_video(path: Path) -> Path:
    """A WebM whose picture size changes on every frame (as some web videos do)."""
    parts = []
    sizes = ["64x48", "30x20", "50x12", "16x40", "64x48", "22x22", "40x30", "10x46"] * 3
    for i, s in enumerate(sizes):
        part = path.with_name(f"part{i}.webm")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                        f"color=c={'red' if i < 12 else 'blue'}:s={s}:r=10:d=0.1",
                        "-c:v", "libvpx", "-b:v", "200k", str(part)], check=True)
        parts.append(part)
    listing = path.with_name("parts.txt")
    listing.write_text("".join(f"file '{p.name}'\n" for p in parts))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
                    "-c", "copy", str(path)], check=True)
    return path


def test_clip_frames_of_a_stream_that_changes_size(tmp_path):
    video = make_resizing_video(tmp_path / "resize.webm")
    for n in (2, 8):
        imgs = frames.clip_frames(video, 0.0, 2.4, n, 768)
        assert len(imgs) == n
        assert {i.shape for i in imgs} == {(48, 64, 3)}  # the declared size, never a stray one
    assert is_red(imgs[0]) and not is_red(imgs[-1])  # in time order (n=8: slots well inside each half)


def test_frames_of_a_damaged_file(tmp_path):
    """A file that stops decoding part-way: frames past the damage are missing, not an error,
    and the probe stage's check finds where the picture ends."""
    from videosearch.probe import decodable_end, probe

    video = tmp_path / "ok.mp4"  # 4 s of moving picture, a keyframe every half second
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=64x48:r=10:d=4",
                    "-c:v", "libx264", "-g", "5", "-pix_fmt", "yuv420p", str(video)], check=True)
    data = bytearray(video.read_bytes())
    mdat = data.find(b"mdat")  # the box: 4-byte size, then "mdat", then the frame data
    end = mdat - 4 + int.from_bytes(data[mdat - 4:mdat], "big")
    cut = mdat + 4 + (end - mdat - 4) // 3  # damage the last two thirds of the frame data
    data[cut:end] = bytes(end - cut)
    damaged = tmp_path / "damaged.mp4"
    damaged.write_bytes(bytes(data))

    info, _ = probe(damaged)
    end = decodable_end(damaged, info.duration)
    assert end is not None and 0.5 < end < info.duration - 1
    assert frames.extract_frame(damaged, 3.5, 768) is None
    assert len(frames.clip_frames(damaged, 0.0, end, 4, 768)) == 4
    assert decodable_end(video, probe(video)[0].duration) is None


def test_extract_frame_of_a_stream_that_changes_size(tmp_path):
    video = make_resizing_video(tmp_path / "resize.webm")
    assert frames.extract_frame(video, 0.55, 768).shape == (48, 64, 3)  # a 22x22 frame, stretched
