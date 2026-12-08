import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from videosearch import caption, db, embed, eval as ev
from videosearch import experiment as ex
from videosearch.cli import main
from videosearch.ingest import Ingest, StopSignal
from videosearch.search import Searcher
from test_ingest import drop, env, make_video  # noqa: F401  (env is a fixture)
from test_search import add_clip, add_video

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


# ------------------------------------------------------------------ prompt and text

def test_caption2_uses_the_rich_prompt():
    p = ex.caption2_prompt("hello", "English", None, "loud")
    assert p == caption.rich_prompt("hello", "English", None, "loud")
    assert ex.CAPTION2_MAX_NEW_TOKENS == caption.RICH_MAX_NEW_TOKENS == 160


def test_variant_text_audio():
    t = ex.variant_text("audio", "こんにちは", "SALE", "Japanese", "fast speech in Japanese", "ignored")
    assert t == "Speech (Japanese): こんにちは\nOn-screen text: SALE\nAudio: fast speech in Japanese"
    assert ex.variant_text("audio", "hi", None, None, None, None) == "Speech: hi"
    assert ex.variant_text("audio", None, None, None, "loud; music", None) == "Audio: loud; music"
    assert ex.variant_text("audio", None, None, None, None, None) == ""
    # the speech and on-screen lines are the ones the default embedding text has
    assert ex.variant_text("audio", "hi there", "SALE", None, "loud", None) == \
        "Speech: hi there\nOn-screen text: SALE\nAudio: loud"


def test_variant_text_rich():
    t = ex.variant_text("rich", "こんにちは", "SALE", "Japanese", "fast speech in Japanese",
                        "Two men talk quickly outdoors.")
    assert t.splitlines() == ["Description: Two men talk quickly outdoors.",
                              "Audio: fast speech in Japanese", "Speech (Japanese): こんにちは",
                              "On-screen text: SALE"]
    assert ex.variant_text("rich", None, None, None, None, "A cat.") == "Description: A cat."
    with pytest.raises(ValueError):
        ex.variant_text("nope", None, None, None, None, None)


# ------------------------------------------------------------------ runs

@pytest.fixture
def library(env, tmp_path, fake_captioner):
    cfg, con = env
    drop(make_video(tmp_path / "v.mp4", seconds=2), cfg.folders.inbox)
    drop(make_video(tmp_path / "w.mp4", seconds=2, color="blue"), cfg.folders.inbox)
    assert Ingest(cfg, con).run().done == 2
    return cfg, con


def shas(con):
    return [r[0] for r in con.execute("SELECT sha256 FROM videos ORDER BY id")]


@needs_ffmpeg
def test_caption2_never_touches_the_normal_caption(library, fake_captioner):
    cfg, con = library
    sha = shas(con)[0]
    normal_json = (cfg.folders.sidecars / sha / "captions.json").read_bytes()
    fake_captioner.text = "Two people talk."
    fake_captioner.calls.clear(); fake_captioner.prompts.clear()

    r = ex.run_caption2(cfg, con)

    assert (r.done, r.failed, r.clips) == (2, 0, 2) and len(fake_captioner.calls) == 2
    assert (cfg.folders.sidecars / sha / "captions.json").read_bytes() == normal_json
    assert {row[0] for row in con.execute("SELECT caption FROM clips")} == {"A red square on a plain background."}
    out = json.loads((cfg.folders.sidecars / sha / "exp" / "caption2.json").read_text())
    assert out["clips"] == {"0": "Two people talk."} and out["max_new_tokens"] == 160
    prompt, tokens = fake_captioner.prompts[0]
    assert tokens == 160 and "Transcript (English): Hello there." in prompt
    assert "Sound facts:\n- speech in English" in prompt and prompt == out["prompts"]["0"]
    assert ex.load_caption2(cfg.folders.sidecars, sha) == {0: "Two people talk."}


@needs_ffmpeg
def test_caption2_resumes_limit_and_force(library, fake_captioner):
    cfg, con = library
    fake_captioner.calls.clear()
    r = ex.run_caption2(cfg, con, limit=1)
    assert (r.done, r.left_for_next_run) == (1, 1)
    r = ex.run_caption2(cfg, con)
    assert (r.done, r.skipped) == (1, 1)                      # the first one is not redone
    assert ex.run_caption2(cfg, con).done == 0
    assert ex.run_caption2(cfg, con, force=True).done == 2
    stopper = StopSignal()
    stopper.requested = True
    r = ex.run_caption2(cfg, con, stopper, force=True)
    assert r.done == 0 and r.stopped == "interrupted" and r.left_for_next_run == 2


@needs_ffmpeg
def test_caption2_failure_is_counted_and_logged(library, fake_captioner):
    cfg, con = library

    def broken(images, fps, prompt=None, max_new_tokens=None):
        raise RuntimeError("model fell over")

    fake_captioner.caption = broken
    r = ex.run_caption2(cfg, con)
    assert (r.done, r.failed) == (0, 2) and len(r.failures) == 2


@needs_ffmpeg
def test_embed_variants_write_aligned_sidecars(library, fake_embedder, fake_captioner):
    cfg, con = library
    ex.run_caption2(cfg, con)
    fake_embedder.calls.clear()
    for name in ("audio", "rich"):
        r = ex.run_embed(cfg, con, name)
        assert (r.done, r.failed) == (2, 0)
    sha = shas(con)[0]
    d = cfg.folders.sidecars / sha / "exp"
    arr = np.load(d / "audio.npy")
    assert arr.dtype == np.float16 and arr.shape == (1, embed.DIMS)
    info = json.loads((d / "audio.json").read_text())
    assert info["variant"] == "audio" and info["clips"]["0"]["frames"] >= 2
    texts = [c[2] for c in fake_embedder.calls]
    assert any(t.startswith("Speech (English): Hello there.") and "\nAudio: " in t for t in texts)
    assert any(t.startswith("Description: A red square") and "Speech (English)" in t for t in texts)
    # same frames as the normal embedding: only the text differs; vectors differ from the stored ones
    stored = np.load(cfg.folders.sidecars / sha / "embed.npy")
    assert stored.shape == arr.shape and not np.array_equal(stored, arr)
    assert np.allclose(np.load(d / "rich.npy").astype(np.float32),
                       embed.unit(fake_embedder._vec(info_text(d / "rich.json"))), atol=1e-2)
    # nothing in the normal index moved
    assert con.execute("SELECT COUNT(*) FROM clip_vec").fetchone()[0] == 2


def info_text(path):
    return json.loads(path.read_text())["clips"]["0"]["text"]


@needs_ffmpeg
def test_embed_resumes_and_needs_prerequisites(library, fake_embedder, fake_captioner):
    cfg, con = library
    r = ex.run_embed(cfg, con, "rich")                     # no caption2 yet
    assert (r.done, r.failed) == (0, 2)
    ex.run_caption2(cfg, con)
    assert ex.run_embed(cfg, con, "rich").done == 2
    n = len(fake_embedder.calls)
    r = ex.run_embed(cfg, con, "rich")
    assert (r.done, r.skipped) == (0, 2) and len(fake_embedder.calls) == n
    assert ex.run_embed(cfg, con, "rich", limit=1, force=True).done == 1
    with pytest.raises(ex.ExperimentError):
        ex.run_embed(cfg, con, "other")
    for sha in shas(con):                                   # without audio notes: fails clearly
        (cfg.folders.sidecars / sha / "audio.json").unlink()
    assert ex.run_embed(cfg, con, "audio").failed == 2


@needs_ffmpeg
def test_cli_experiment_commands(library, config_file, capsys, fake_captioner):
    assert main(["-c", str(config_file), "experiment", "caption2", "--limit", "1"]) == 0
    out = capsys.readouterr().out
    assert "caption2: 1 video(s) / 1 clip(s) done" in out and "left for next run 1" in out
    assert main(["-c", str(config_file), "experiment", "caption2"]) == 0
    assert main(["-c", str(config_file), "experiment", "embed", "--name", "rich"]) == 0
    assert "embed: 2 video(s)" in capsys.readouterr().out.split("caption2:")[-1]
    assert main(["-c", str(config_file), "experiment", "embed", "--name", "nope"]) == 2


# ------------------------------------------------------------------ eval variants

@pytest.fixture
def exp_library(tmp_path):
    con = db.connect(":memory:")
    a, b = add_video(con, "alpha.mp4"), add_video(con, "beta.mp4")
    add_clip(con, a, 1, transcript="zebra crossing the street", start=10, end=20)   # idx 1 first
    add_clip(con, a, 0, transcript="ocean waves at night", start=0, end=10)
    add_clip(con, b, 0, transcript="mountain snow falling")
    rng = np.random.default_rng(0)
    side = tmp_path / "sidecars"
    mats = {}
    for sha, n in (("sha-alpha.mp4", 2), ("sha-beta.mp4", 1)):
        m = rng.normal(size=(n, embed.DIMS)).astype(np.float16)
        (side / sha / "exp").mkdir(parents=True)
        np.save(side / sha / "exp" / "rich.npy", m)
        mats[sha] = m
    yield con, side, mats
    con.close()


def test_matrix_rows_follow_the_searchers_clip_order(exp_library):
    con, side, mats = exp_library
    s = Searcher(con, sidecars=side)
    got = ex.matrix_loader("rich")(s)
    rows = {r["id"]: (r["sha256"], r["idx"]) for r in con.execute(
        "SELECT c.id, c.idx, v.sha256 FROM clips c JOIN videos v ON v.id=c.video_id")}
    assert got.shape == (3, embed.DIMS) and got.dtype == np.float16
    for i, cid in enumerate(s._ids):
        sha, idx = rows[int(cid)]
        assert np.array_equal(got[i], mats[sha][idx])


def test_missing_vectors_are_an_error_not_a_mix(exp_library):
    con, side, _ = exp_library
    s = Searcher(con, sidecars=side)
    with pytest.raises(ex.ExperimentError, match="3 of 3.*experiment embed --name audio"):
        ex.matrix_loader("audio")(s)
    shutil.rmtree(side / "sha-beta.mp4")
    with pytest.raises(ex.ExperimentError, match="1 of 3"):
        ex.matrix_loader("rich")(s)
    with pytest.raises(ex.ExperimentError, match="no sidecars"):
        ex.matrix_loader("rich")(Searcher(con))


def test_eval_variants_registered_and_use_the_matrices(exp_library):
    con, side, mats = exp_library
    assert {"audio", "rich", "audio_hybrid", "rich_hybrid"} <= set(ev.VARIANTS)
    assert "rich" not in ev.DEFAULT_VARIANTS and "hybrid" in ev.DEFAULT_VARIANTS
    assert ev.VARIANTS["rich"].retrievers == {"vector"}
    assert ev.VARIANTS["rich_hybrid"].retrievers == {"vector", "keyword"}
    s = Searcher(con, sidecars=side)
    video = {r["orig_name"]: r["id"] for r in con.execute("SELECT id, orig_name FROM videos")}
    q = ev.EvalQuery(1, "zebra crossing", "descriptive", ["beta"], {video["beta.mp4"]}, ["beta.mp4"])
    with ev.applied(s, ev.VARIANTS["rich"]):
        assert s.matrix_override is not None and s.matrix_override.shape == s._matrix.shape
        ranks_rich = ev.measure(s, q).rank
    assert s.matrix_override is None
    with ev.applied(s, ev.VARIANTS["vector"]):
        ranks_base = ev.measure(s, q).rank
    assert ranks_base is not None and ranks_rich is not None
    report = ev.run(s, [q], [ev.VARIANTS["rich"], ev.VARIANTS["rich_hybrid"]])
    assert set(report) == {"rich", "rich_hybrid"}


def test_eval_cli_experimental_variant_without_vectors_fails_clearly(config_file, tmp_path, capsys):
    from videosearch.config import ensure_folders, load_config

    cfg = load_config(config_file)
    ensure_folders(cfg)
    con = db.connect(cfg.folders.db_path)
    add_clip(con, add_video(con, "alpha.mp4"), 0, transcript="zebra crossing")
    con.close()
    f = tmp_path / "q.txt"
    f.write_text("zebra crossing | alpha\n", encoding="utf-8")
    assert main(["-c", str(config_file), "eval", str(f), "--variants", "rich"]) == 2
    assert "experiment embed --name rich" in capsys.readouterr().err


# ------------------------------------------------------------------ composed

def test_speech_prompt_and_visual_prompt():
    p = caption.speech_prompt("konnichiwa " * 400, "Japanese")
    assert p.startswith("Transcript (Japanese):\n") and "1-2 English sentences" in p
    assert len(p) < caption.SPEECH_TRANSCRIPT_MAX_CHARS + 300 and p.count("konnichiwa") < 400
    assert caption.speech_prompt("la la", None).startswith("Transcript (unknown language)")
    assert "song is about" in caption.speech_prompt("la la", "English", singing=True)
    assert "Transcript" not in caption.VISUAL_PROMPT and "sound" not in caption.VISUAL_PROMPT.lower()
    assert caption.is_singing("singing in English; loud") and not caption.is_singing("fast speech")


def test_clean_visual_only_drops_meta_leaks():
    t = "A man holds a cane. The transcript says hello. He looks surprised."
    assert caption.clean_visual(t) == "A man holds a cane. He looks surprised."
    assert caption.clean_visual("The audio notes say it is loud.") == "The audio notes say it is loud."


def test_variant_text_composed():
    args = ("hello", "SALE", "English", "loud", None, "Two men talk.", "They greet each other.")
    t = ex.variant_text("composed", *args)
    assert t.splitlines() == ["Description: Two men talk.", "Speech summary: They greet each other.",
                              "Audio: loud", "Speech (English): hello", "On-screen text: SALE"]
    n = ex.variant_text("composed_novis", *args)
    assert n.splitlines() == t.splitlines()[1:]
    assert ex.variant_text("composed", None, None, None, None, None, "A cat.", None) == "Description: A cat."
    assert ex.variant_text("composed", None, None, None, None, None, " ", "") == ""


def test_variant_text_composed_nosum():
    args = ("hello", "SALE", "English", "loud", None, "Two men talk.", "They greet each other.")
    t = ex.variant_text("composed_nosum", *args)
    assert t.splitlines() == ["Description: Two men talk.", "Audio: loud",
                              "Speech (English): hello", "On-screen text: SALE"]
    assert ex.variant_text("composed_nosum", None, None, None, None, None, "A cat.", "x") == "Description: A cat."
    assert ex.variant_text("composed_nosum", None, None, None, "loud", None, None, "x") == "Audio: loud"


@needs_ffmpeg
def test_caption_visual_uses_the_visual_prompt(library, fake_captioner):
    cfg, con = library
    fake_captioner.text = "A man waves. The transcript is short."
    fake_captioner.prompts.clear()
    r = ex.run_caption_visual(cfg, con)
    assert (r.done, r.failed, r.clips) == (2, 0, 2)
    prompt, tokens = fake_captioner.prompts[0]
    assert prompt == caption.VISUAL_PROMPT and tokens == caption.VISUAL_MAX_NEW_TOKENS
    sha = shas(con)[0]
    out = json.loads((cfg.folders.sidecars / sha / "exp" / "caption_visual.json").read_text())
    assert out["clips"] == {"0": "A man waves."} and "uncleaned" in out
    assert ex.load_visual(cfg.folders.sidecars, sha) == {0: "A man waves."}
    assert ex.run_caption_visual(cfg, con).done == 0


@needs_ffmpeg
def test_speech_summary_is_text_only_and_skips(library, fake_captioner):
    cfg, con = library
    sidecars = cfg.folders.sidecars
    s0, s1 = shas(con)
    con.execute("UPDATE clips SET transcript='' WHERE video_id=(SELECT id FROM videos WHERE sha256=?)", (s1,))
    con.commit()
    fake_captioner.calls.clear()
    r = ex.run_speech_summary(cfg, con)
    assert (r.done, r.failed, r.clips) == (2, 0, 1)
    assert fake_captioner.calls == [] and len(fake_captioner.text_calls) == 1   # no frames, one call
    prompt, tokens = fake_captioner.text_calls[0]
    assert "Transcript (English): Hello there." in prompt or "Hello there." in prompt
    assert tokens == caption.SPEECH_MAX_NEW_TOKENS == 80
    assert ex.load_summary(sidecars, s0) == {0: "Someone greets another person."}
    assert ex.load_summary(sidecars, s1) == {0: ""}


@needs_ffmpeg
def test_speech_summary_for_singing_is_marked_as_lyrics(library, fake_captioner):
    cfg, con = library
    sha = shas(con)[0]
    path = cfg.folders.sidecars / sha / "audio.json"
    data = json.loads(path.read_text())
    data["clips"]["0"]["notes"] = "singing in English"
    path.write_text(json.dumps(data))
    ex.run_speech_summary(cfg, con)
    assert ex.load_summary(cfg.folders.sidecars, sha)[0].startswith("Song lyrics in English: ")
    assert "song is about" in fake_captioner.text_calls[0][0]


@needs_ffmpeg
def test_embed_composed_variants(library, fake_embedder, fake_captioner, config_file, capsys):
    cfg, con = library
    r = ex.run_embed(cfg, con, "composed_novis")           # no summaries yet
    assert (r.done, r.failed) == (0, 2)
    assert main(["-c", str(config_file), "experiment", "speech-summary"]) == 0
    assert ex.run_embed(cfg, con, "composed").failed == 2  # still no visual captions
    assert main(["-c", str(config_file), "experiment", "caption-visual"]) == 0
    fake_embedder.calls.clear()
    assert ex.run_embed(cfg, con, "composed").done == 2
    assert ex.run_embed(cfg, con, "composed_novis").done == 2
    texts = [c[2] for c in fake_embedder.calls]
    assert any(t.startswith("Description: A red square") and "\nSpeech summary: Someone greets" in t
               for t in texts)
    assert any(t.startswith("Speech summary: Someone greets") and "Description" not in t for t in texts)
    assert main(["-c", str(config_file), "experiment", "embed", "--name", "composed"]) == 0


@needs_ffmpeg
def test_embed_composed_nosum_needs_no_summary(library, fake_embedder, fake_captioner, config_file):
    cfg, con = library
    assert ex.run_embed(cfg, con, "composed_nosum").failed == 2   # no visual captions yet
    assert main(["-c", str(config_file), "experiment", "caption-visual"]) == 0
    fake_embedder.calls.clear()
    assert ex.run_embed(cfg, con, "composed_nosum").done == 2     # no speech_summary.json exists
    texts = [c[2] for c in fake_embedder.calls]
    assert any(t.startswith("Description: A red square") for t in texts)
    assert not any("Speech summary" in t for t in texts)
    assert main(["-c", str(config_file), "experiment", "embed", "--name", "composed_nosum"]) == 0


def test_composed_nosum_eval_variants_registered():
    assert {"composed_nosum", "composed_nosum_hybrid"} <= set(ev.VARIANTS)
    assert ev.VARIANTS["composed_nosum"].retrievers == {"vector"}
    assert ev.VARIANTS["composed_nosum_hybrid"].retrievers == {"vector", "keyword"}
    assert not {"composed_nosum", "composed_nosum_hybrid"} & set(ev.DEFAULT_VARIANTS)


def test_composed_eval_variants_registered():
    assert {"composed", "composed_novis", "composed_hybrid"} <= set(ev.VARIANTS)
    assert ev.VARIANTS["composed_hybrid"].retrievers == {"vector", "keyword"}
    assert not {"composed", "composed_novis"} & set(ev.DEFAULT_VARIANTS)


# ------------------------------------------------------------------ composed_tr

def set_lang(con, video_sha, lang):
    con.execute("UPDATE videos SET speech_lang=? WHERE sha256=?", (lang, video_sha))
    con.commit()


def test_tr_prompt_rules_text():
    p = caption.tr_prompt("konnichiwa " * 400, "Japanese")
    assert p.startswith("Transcript (Japanese):\n") and p.count("konnichiwa") < 400
    for part in ("in English", "at most 2 short sentences", "what is said and what it is about",
                 "Do not describe feelings, tone, mood or intentions unless the words themselves say them",
                 "Do not add facts that are not in the words", "No preamble"):
        assert part in p
    s = caption.tr_prompt("la la", "Spanish", singing=True)
    assert s.startswith("Song lyrics (Spanish):") and "one short sentence" in s
    assert "Do not add facts that are not in the words" in s and "feelings" in s
    assert caption.TR_MAX_NEW_TOKENS == 60 and caption.TR_REPETITION_PENALTY == 1.15


def test_clean_translation():
    c = caption.clean_translation
    assert c("He greets. He leaves. He sleeps.") == "He greets. He leaves."
    assert c("He greets. He greets. He leaves.") == "He greets. He leaves."
    assert c("He greets. He leav") == "He greets."
    assert c("He greets and") == "He greets and"          # a lone fragment is kept
    assert c("  A   b.\n C d. ") == "A b. C d."
    assert c("") == ""


def test_generate_text_passes_the_repetition_penalty():
    class Tensor:
        shape = (1, 2)

        def __getitem__(self, k):
            return self

    class Inputs(dict):
        def to(self, device):
            return self

    class Model:
        kwargs = None

        def generate(self, **kw):
            Model.kwargs = kw

            class Out:
                def __getitem__(s, k):
                    return [1]
            return Out()

    class Proc:
        def apply_chat_template(self, *a, **k):
            return "t"

        def __call__(self, **k):
            return Inputs(input_ids=Tensor())

        def decode(self, ids, skip_special_tokens):
            return " ok "

    class Torch:
        import contextlib
        inference_mode = staticmethod(contextlib.nullcontext)

    cap = object.__new__(caption.Captioner)
    cap.model, cap.processor, cap.torch, cap.device = Model(), Proc(), Torch, "cpu"
    assert cap.generate_text("p", 60, repetition_penalty=1.15) == "ok"
    assert Model.kwargs["repetition_penalty"] == 1.15 and Model.kwargs["do_sample"] is False
    assert Model.kwargs["max_new_tokens"] == 60
    cap.generate_text("p", 60)
    assert "repetition_penalty" not in Model.kwargs


def test_variant_text_composed_tr():
    args = ("Hola", "SALE", "Spanish", "fast speech in Spanish", None, "Two men talk.",
            "They greet each other.")
    assert ex.variant_text("composed_tr", *args).splitlines() == [
        "Description: Two men talk.", "Speech summary (English): They greet each other.",
        "Audio: fast speech in Spanish", "Speech (Spanish): Hola", "On-screen text: SALE"]
    assert ex.variant_text("composed_tr", "Hola", None, "Spanish", None, None, "A cat.", "") \
        == "Description: A cat.\nSpeech (Spanish): Hola"
    assert ex.variant_text("composed_tr", None, None, None, None, None, None, None) == ""


@needs_ffmpeg
def test_speech_tr_skips_english_and_summarises_other_languages(library, fake_captioner):
    cfg, con = library
    sidecars = cfg.folders.sidecars
    s0, s1 = shas(con)
    set_lang(con, s0, "en")
    set_lang(con, s1, "ja")
    fake_captioner.text_reply = "He greets. He greets. He leaves. He sleeps."
    fake_captioner.calls.clear()
    r = ex.run_speech_tr(cfg, con)
    assert (r.done, r.failed, r.clips) == (2, 0, 1)
    assert len(fake_captioner.text_calls) == 1 and fake_captioner.calls == []
    prompt, tokens = fake_captioner.text_calls[0]
    assert "Transcript (Japanese)" in prompt and "in English" in prompt
    assert tokens == 60 and fake_captioner.text_penalties == [1.15]
    assert ex.load_summary_tr(sidecars, s0) == {0: ""}
    assert ex.load_summary_tr(sidecars, s1) == {0: "He greets. He leaves."}
    assert not (sidecars / s1 / "exp" / "speech_summary.json").exists()
    assert ex.run_speech_tr(cfg, con).done == 0          # resumes


@needs_ffmpeg
def test_speech_tr_unknown_language_and_empty_transcript_are_skipped(library, fake_captioner):
    cfg, con = library
    s0, s1 = shas(con)
    set_lang(con, s0, "unknown")
    set_lang(con, s1, "es")
    con.execute("UPDATE clips SET transcript='' WHERE video_id=(SELECT id FROM videos WHERE sha256=?)", (s1,))
    con.commit()
    assert ex.run_speech_tr(cfg, con).clips == 0
    assert fake_captioner.text_calls == []


@needs_ffmpeg
def test_speech_tr_singing_is_marked_as_lyrics(library, fake_captioner):
    cfg, con = library
    s0, s1 = shas(con)
    set_lang(con, s0, "es")
    set_lang(con, s1, "en")
    path = cfg.folders.sidecars / s0 / "audio.json"
    data = json.loads(path.read_text())
    data["clips"]["0"]["notes"] = "singing in Spanish"
    path.write_text(json.dumps(data))
    ex.run_speech_tr(cfg, con)
    assert ex.load_summary_tr(cfg.folders.sidecars, s0)[0].startswith("Song lyrics in Spanish: ")
    assert "Song lyrics (Spanish)" in fake_captioner.text_calls[0][0]


@needs_ffmpeg
def test_embed_composed_tr(library, fake_embedder, fake_captioner, config_file):
    cfg, con = library
    s0, s1 = shas(con)
    set_lang(con, s0, "en")
    set_lang(con, s1, "ja")
    assert ex.run_embed(cfg, con, "composed_tr").failed == 2          # nothing yet
    assert main(["-c", str(config_file), "experiment", "caption-visual"]) == 0
    assert ex.run_embed(cfg, con, "composed_tr", force=True).failed == 2   # no speech_tr yet
    assert main(["-c", str(config_file), "experiment", "speech-tr"]) == 0
    fake_embedder.calls.clear()
    assert ex.run_embed(cfg, con, "composed_tr", force=True).done == 2
    texts = [c[2] for c in fake_embedder.calls]
    assert sum("Speech summary (English)" in t for t in texts) == 1
    assert all(t.startswith("Description: A red square") for t in texts)
    assert main(["-c", str(config_file), "experiment", "embed", "--name", "composed_tr"]) == 0


def test_composed_tr_eval_variants_registered():
    assert {"composed_tr", "composed_tr_hybrid"} <= set(ev.VARIANTS)
    assert ev.VARIANTS["composed_tr"].retrievers == {"vector"}
    assert ev.VARIANTS["composed_tr_hybrid"].retrievers == {"vector", "keyword"}
    assert not {"composed_tr", "composed_tr_hybrid"} & set(ev.DEFAULT_VARIANTS)


# ------------------------------------------------------------------ composed_wtr

class FakeTranslator:
    """Stands in for the multilingual Whisper model: returns fixed translated segments."""

    def __init__(self, segments=(("He greets them.", 0.0, 0.8), ("Thank you.", 0.8, 1.0))):
        self.segments = segments
        self.calls = []

    def transcribe(self, audio, **kwargs):
        from types import SimpleNamespace as NS

        self.calls.append(kwargs)
        return iter([NS(start=s, end=e, text=" " + t) for t, s, e in self.segments]), \
            NS(language=kwargs.get("language"), language_probability=1.0)


def test_variant_text_composed_wtr():
    args = ("Hola", "SALE", "Spanish", "fast speech", None, "Two men talk.", None, "Hello.")
    for name in ("composed_wtr", "composed_wtr_turbo"):
        assert ex.variant_text(name, *args).splitlines() == [
            "Description: Two men talk.", "Audio: fast speech", "Speech (Spanish): Hola",
            "Speech (English translation): Hello.", "On-screen text: SALE"]
        no_tr = ex.variant_text(name, "Hola", "SALE", "Spanish", "fast speech", None,
                                "Two men talk.", None, "")
        assert no_tr == embed.clip_text("Two men talk.", "fast speech", "Hola", "Spanish", "SALE")
    assert ex.variant_text("composed_wtr", None, None, None, None, None, None, None, "x") == ""


@needs_ffmpeg
def test_speech_wtr_translates_non_english_only_and_splits_by_midpoint(library):
    cfg, con = library
    s0, s1 = shas(con)
    set_lang(con, s0, "en")
    set_lang(con, s1, "ja")
    fake = FakeTranslator()
    loads = []

    def factory(name):
        loads.append(name)
        return fake

    r = ex.run_speech_wtr(cfg, con, model_factory=factory)
    assert (r.done, r.failed, r.clips) == (2, 0, 1)
    assert loads == ["large-v3"] and len(fake.calls) == 1
    kw = fake.calls[0]
    assert kw["task"] == "translate" and kw["language"] == "ja" and kw["beam_size"] == 5
    assert kw["vad_filter"] is False and kw["condition_on_previous_text"] is False
    assert not kw.get("word_timestamps")
    sidecars = cfg.folders.sidecars
    assert ex.load_wtr(sidecars, s0, "composed_wtr") == {0: ""}
    assert ex.load_wtr(sidecars, s1, "composed_wtr") == {0: "He greets them."}   # stock phrase dropped
    data = json.loads((sidecars / s1 / "exp" / "speech_wtr_large-v3.json").read_text())
    assert data["model"] == "large-v3" and data["language"] == "ja" and len(data["segments"]) == 2
    assert ex.run_speech_wtr(cfg, con, model_factory=factory).done == 0           # resumes
    assert loads == ["large-v3"]


@needs_ffmpeg
def test_speech_wtr_clip_split_uses_segment_midpoints(library):
    cfg, con = library
    s0, s1 = shas(con)
    set_lang(con, s0, "unknown")
    set_lang(con, s1, "es")
    con.execute("DELETE FROM clips WHERE video_id=(SELECT id FROM videos WHERE sha256=?)", (s1,))
    for idx, (a, b) in enumerate(((0.0, 1.0), (1.0, 2.0))):
        con.execute("INSERT INTO clips (video_id, idx, start_s, end_s, transcript) "
                    "SELECT id, ?, ?, ?, 'hola' FROM videos WHERE sha256=?", (idx, a, b, s1))
    con.commit()
    fake = FakeTranslator((("First.", 0.2, 0.6), ("Straddles.", 0.8, 1.4), ("Last.", 1.5, 1.9)))
    ex.run_speech_wtr(cfg, con, model_factory=lambda name: fake, whisper_model="large-v3-turbo")
    out = ex.load_wtr(cfg.folders.sidecars, s1, "composed_wtr_turbo")
    assert out == {0: "First.", 1: "Straddles. Last."}


@needs_ffmpeg
def test_speech_wtr_english_unknown_and_empty_never_load_the_model(library):
    cfg, con = library
    s0, s1 = shas(con)
    set_lang(con, s0, "en")
    set_lang(con, s1, "unknown")

    def factory(name):
        raise AssertionError("model must not load")

    r = ex.run_speech_wtr(cfg, con, model_factory=factory)
    assert (r.done, r.failed, r.clips) == (2, 0, 0)
    assert ex.load_wtr(cfg.folders.sidecars, s1, "composed_wtr") == {0: ""}
    set_lang(con, s1, "ja")
    con.execute("UPDATE clips SET transcript='' WHERE video_id=(SELECT id FROM videos WHERE sha256=?)", (s1,))
    con.commit()
    assert ex.run_speech_wtr(cfg, con, force=True, model_factory=factory).failed == 0


def test_speech_wtr_rejects_unknown_model():
    with pytest.raises(ex.ExperimentError):
        ex.run_speech_wtr(None, None, whisper_model="tiny")


@needs_ffmpeg
def test_embed_composed_wtr(library, fake_embedder, config_file, monkeypatch):
    cfg, con = library
    s0, s1 = shas(con)
    set_lang(con, s0, "en")
    set_lang(con, s1, "ja")
    assert main(["-c", str(config_file), "experiment", "caption-visual"]) == 0
    assert ex.run_embed(cfg, con, "composed_wtr", force=True).failed == 2        # no speech_wtr yet
    fake = FakeTranslator()
    monkeypatch.setattr("videosearch.transcribe.load_model", lambda name="x": fake)
    assert main(["-c", str(config_file), "experiment", "speech-wtr"]) == 0
    assert ex.run_embed(cfg, con, "composed_wtr_turbo", force=True).failed == 2  # turbo file missing
    fake_embedder.calls.clear()
    assert ex.run_embed(cfg, con, "composed_wtr", force=True).done == 2
    texts = [c[2] for c in fake_embedder.calls]
    assert sum("Speech (English translation): He greets them." in t for t in texts) == 1
    assert main(["-c", str(config_file), "experiment", "speech-wtr", "--model", "large-v3-turbo"]) == 0
    assert main(["-c", str(config_file), "experiment", "embed", "--name", "composed_wtr_turbo"]) == 0


def test_composed_wtr_eval_variants_registered():
    names = {"composed_wtr", "composed_wtr_hybrid", "composed_wtr_turbo", "composed_wtr_turbo_hybrid"}
    assert names <= set(ev.VARIANTS)
    assert ev.VARIANTS["composed_wtr"].retrievers == {"vector"}
    assert ev.VARIANTS["composed_wtr_turbo_hybrid"].retrievers == {"vector", "keyword"}
    assert not names & set(ev.DEFAULT_VARIANTS)
