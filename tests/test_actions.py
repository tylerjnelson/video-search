"""Clip actions: phrase and mouth parsing, derived notes, stemming and matching, the migration,
the stage (sidecar, derived notes, dependencies, back-fill) and the action retriever."""

import json
import shutil
import sqlite3
from pathlib import Path

import numpy as np
import pytest
import sqlite_vec

from videosearch import actions, caption, db
from videosearch.cli import main
from videosearch.ingest import ActionsStage, Ingest, Video, default_stages, out_of_date
from videosearch.search import Searcher, action_query
from test_search import add_clip, add_video, con, ids  # noqa: F401  (con is a fixture)
from test_upgrade import age, env, library, video_ids  # noqa: F401  (fixtures)

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


# ------------------------------------------------------------------ actions reply

@pytest.mark.parametrize("raw, want", [
    ("dog running, woman singing", ["dog running", "woman singing"]),
    ("Dog Running.", ["dog running"]),
    ("'cat eating', \"man holding cat\"", ["cat eating", "man holding cat"]),
    ("1. cat yawning\n2. man waving", ["cat yawning", "man waving"]),
    ("- cat yawning\n* man waving", ["cat yawning", "man waving"]),
    ("cat licking, cat licking, CAT LICKING.", ["cat licking"]),
    ("kitten playing", ["kitten playing"]),                              # the text is kept
    ("cat, dog running", ["dog running"]),                               # one word is not an action
    ("a b c d e f g", []),                                               # too long
    ("one two three four five six, cat sitting", ["one two three four five six", "cat sitting"]),
    ("a,b c,d e,f g,h i,j k,l m", ["b c", "d e", "f g", "h i", "j k"]),     # at most 5
    ("man holding cat, cat looking at camera, cat yawning, cat licking, person adjusting cat's "
     "costume, cat sleeping", ["man holding cat", "cat looking at camera", "cat yawning",
                               "cat licking", "person adjusting cat's costume"]),
    ("", []),
    (None, []),
])
def test_normalize_actions(raw, want):
    assert actions.normalize_actions(raw) == want


def test_join_and_split_actions():
    assert actions.join_actions(["dog running", "man waving"]) == "dog running, man waving"
    assert actions.split_actions("dog running, man waving") == ["dog running", "man waving"]
    assert actions.split_actions(None) == [] and actions.split_actions("") == []


def test_prompts_keep_the_mouth_example_out_of_the_actions_prompt():
    assert "mouth" not in caption.ACTIONS_PROMPT.lower()
    assert "yes or no" in caption.MOUTH_PROMPT and caption.MOUTH_MAX_NEW_TOKENS == 25
    assert caption.ACTIONS_MAX_NEW_TOKENS == 50


# ------------------------------------------------------------------ mouth reply

@pytest.mark.parametrize("raw, want", [
    ("yes, the cat is moving its mouth as if speaking.", (True, "cat")),
    ("Yes, the person in the video is talking.", (True, "person")),
    ("Yes, the man.", (True, "man")),
    ("yes, a woman is singing", (True, "woman")),
    ("yes, the kittens are singing", (True, "cat")),
    ("Yes, the people in the video are talking", (True, "person")),
    ("yes", (True, None)),
    ("Yes.", (True, None)),
    ("yes, someone is talking", (True, None)),
    ("yes, the video shows singing", (True, None)),                      # "video" names nobody
    ("no", (False, None)),
    ("No, nobody is.", (False, None)),
    ("The cat is moving its mouth", (False, None)),                       # does not start with yes
    ("", (False, None)),
    (None, (False, None)),
])
def test_parse_mouth(raw, want):
    assert tuple(actions.parse_mouth(raw)) == want


# ------------------------------------------------------------------ derived notes

def test_has_music_reads_notes_and_tags():
    assert actions.has_music({"notes": "loud; music", "tags": []})
    assert actions.has_music({"notes": "", "tags": [{"tag": "music", "score": 0.5}]})
    assert actions.has_music({"tags": ["background music"]})
    assert not actions.has_music({"notes": "speech in English", "tags": [{"tag": "laughter"}]})
    assert not actions.has_music(None) and not actions.has_music({})


def test_mouth_with_music_and_no_transcript_adds_singing_along():
    yes_cat = actions.Mouth(True, "cat")
    assert actions.derive(["cat licking"], yes_cat, "", True) == ["cat licking", "cat singing along to music"]
    assert actions.derive([], actions.Mouth(True, None), None, True) == ["someone singing along to music"]
    assert actions.derive(["cat licking"], yes_cat, "   ", False) == ["cat licking"]   # no music, no speech


def test_mouth_with_a_transcript_adds_talking():
    assert actions.derive(["man waving"], actions.Mouth(True, "man"), "hello there", True) \
        == ["man waving", "man talking"]
    assert actions.derive([], actions.Mouth(True, None), "hello", False) == ["someone talking"]


def test_mouth_note_skipped_when_the_phrases_already_say_it_or_the_mouth_is_no():
    for existing in ("woman singing", "man talking", "man speaking", "woman sang", "man chatting"):
        assert actions.derive([existing], actions.Mouth(True, "cat"), "hi", True) == [existing]
        assert actions.derive([existing], actions.Mouth(True, "cat"), "", True) == [existing]
    assert actions.derive(["man waving"], actions.Mouth(False, "man"), "hi", True) == ["man waving"]


# ------------------------------------------------------------------ stems and matching

@pytest.mark.parametrize("words", [
    ["sing", "sings", "singing", "sang", "sung"],
    ["run", "runs", "running", "ran"],
    ["eat", "eats", "eating", "ate", "eaten"],
    ["talk", "talks", "talking", "talked"],
    ["dance", "dances", "dancing", "danced"],
    ["jump", "jumps", "jumping", "jumped"],
    ["hold", "holds", "holding", "held"],
    ["stop", "stopping", "stopped"],
    ["watch", "watches", "watching"],
    ["play", "plays", "playing", "played"],
    ["fly", "flies", "flying", "flew"],
])
def test_stems_of_one_verb_agree(words):
    assert len({actions.stem(w) for w in words}) == 1


def test_stems_of_different_verbs_differ():
    stems = [actions.stem(w) for w in ("sing", "sit", "run", "ring", "bring", "thing", "king")]
    assert len(set(stems)) == len(stems)
    assert actions.stem("kissing") == actions.stem("kiss") == "kiss"
    assert actions.stem("falling") == actions.stem("fall")


def test_phrase_parts_subject_and_verb():
    assert actions.phrase_parts("dog running") == ("dog", "run")
    assert actions.phrase_parts("kitten playing") == ("cat", "play")
    assert actions.phrase_parts("man holding cat") == ("man", "hold")
    assert actions.phrase_parts("cat looking at camera") == ("cat", "look")
    assert actions.phrase_parts("man in a hat talking") == ("man", "talk")
    assert actions.phrase_parts("people dancing") == ("person", "danc")
    assert actions.phrase_parts("dog runs") == ("dog", "run")             # second word as a fallback
    assert actions.phrase_parts("someone singing along to music") == ("someone", "sing")
    assert actions.phrase_parts("cat being held") == ("cat", "hold")      # passive: "being" is skipped
    assert actions.phrase_parts("zorblat") == ("zorblat", None)


def test_match_clip_strong_needs_the_subject_too():
    stems, nouns = action_query("a dog running")
    assert (stems, "dog" in nouns) == ({"dog", "run"}, True)
    assert actions.match_clip(["dog running"], stems, nouns) == (1, 0, True)
    assert actions.match_clip(["cat eating", "cat running"], stems, nouns) == (1, 1, False)
    assert actions.match_clip(["black dog running"], stems, nouns)[2]      # "black dog" is a dog
    assert actions.match_clip(["dog sleeping"], stems, nouns)[0] == 0
    assert actions.match_clip([], stems, nouns) == (0, 0, False)


def test_action_query_skips_filler_and_function_words():
    stems, nouns = action_query("a video of the cat singing")
    assert stems == {"cat", "sing"} and nouns == {"cat", "singing", "cat singing"}


# ------------------------------------------------------------------ migration

def test_migration_adds_actions_and_mouth_columns(tmp_path):
    path = tmp_path / "old.db"
    raw = sqlite3.connect(path, isolation_level=None)
    raw.enable_load_extension(True)
    sqlite_vec.load(raw)
    for version in range(9):                       # a database from before the actions columns
        raw.executescript(f"BEGIN;\n{db.MIGRATIONS[version]}\nPRAGMA user_version = {version + 1};\nCOMMIT;")
    raw.execute("INSERT INTO videos(sha256, path, orig_name, size, mtime) VALUES ('s', 'p', 'n.mp4', 1, 0)")
    raw.execute("INSERT INTO clips(video_id, idx, start_s, end_s, caption) VALUES (1, 0, 0, 1, 'a red box')")
    raw.close()

    con = db.connect(path)
    assert db.schema_version(con) == db.SCHEMA_VERSION
    cols = {r[1] for r in con.execute("PRAGMA table_info(clips)")}
    assert {"actions", "mouth"} <= cols
    assert tuple(con.execute("SELECT actions, mouth FROM clips").fetchone()) == (None, None)
    con.execute("UPDATE clips SET actions='dog running, woman singing', mouth=1")
    assert tuple(con.execute("SELECT actions, mouth FROM clips").fetchone()) == ("dog running, woman singing", 1)
    assert con.execute("SELECT rowid FROM clips_fts WHERE clips_fts MATCH 'red'").fetchall()   # indexes intact
    con.close()


# ------------------------------------------------------------------ stage

def test_stage_is_registered_after_subjects_and_after_its_inputs():
    stages = default_stages()
    names = [s.name for s in stages]
    by = {s.name: s for s in stages}
    assert names.index("subjects") + 1 == names.index("actions") == names.index("embed") - 3
    for dep in ("transcribe", "segment", "audio"):
        assert names.index(dep) < names.index("actions")
    assert by["actions"].backfillable and by["actions"].version == "1"
    assert set(by["actions"].needs) == {"transcribe", "segment", "audio"}
    assert by["actions"].model_group == by["caption"].model_group == by["subjects"].model_group is not None
    assert "actions" not in (by["embed"].needs or ())            # not part of the embedding text


class ScriptedCaptioner:
    """Answers the two actions prompts from per-clip scripts; counts prompts and frame decodes."""

    def __init__(self, actions_replies, mouth_replies):
        self.actions_replies, self.mouth_replies = list(actions_replies), list(mouth_replies)
        self.prompts = []

    def caption(self, images, fps, prompt=None, max_new_tokens=None):
        self.prompts.append((prompt, max_new_tokens, id(images)))
        if prompt == caption.ACTIONS_PROMPT:
            return self.actions_replies.pop(0)
        assert prompt == caption.MOUTH_PROMPT
        return self.mouth_replies.pop(0)


@pytest.fixture
def staged(con, tmp_path, monkeypatch):
    """A video with three clips (transcript on the first), an audio sidecar with music on the
    second and third, and frames faked so no ffmpeg runs."""
    decodes = []
    monkeypatch.setattr("videosearch.frames.clip_frames",
                        lambda path, s, e, n, side: (decodes.append((s, e, n, side)),
                                                     [np.zeros((4, 4, 3), np.uint8)] * n)[1])
    vid = add_video(con, "a.mp4")
    for i in range(3):
        add_clip(con, vid, i, vec_text="y1", start=float(i), end=float(i + 1),
                 transcript="hello there" if i == 0 else None)
    side = tmp_path / "sc"
    side.mkdir()
    (side / "audio.json").write_text(json.dumps({"clips": {
        "0": {"notes": "speech in English", "tags": []},
        "1": {"notes": "loud; music", "tags": [{"tag": "music"}]},
        "2": {"notes": "", "tags": []}}}))
    return Video(vid, Path("/lib/a.mp4"), "sha-a.mp4", side), decodes


def test_stage_stores_columns_and_sidecar_with_derived_notes(con, staged):
    video, decodes = staged
    model = ScriptedCaptioner(
        ["Dog running, 'woman singing'.", "cat licking, cat licking", "man waving"],
        ["yes, the man is talking", "yes, the cat is moving its mouth", "no"])
    stage = ActionsStage()
    stage.model = model
    stage.run(con, video)

    rows = {r["idx"]: (r["actions"], r["mouth"]) for r in con.execute("SELECT idx, actions, mouth FROM clips")}
    assert rows[0] == ("dog running, woman singing", 1)        # "woman singing" already there: no note
    assert rows[1] == ("cat licking, cat singing along to music", 1)   # no transcript, music
    assert rows[2] == ("man waving", 0)
    assert len(decodes) == 3                                   # frames decoded once per clip, both prompts
    assert [p[:2] for p in model.prompts[:2]] == [(caption.ACTIONS_PROMPT, caption.ACTIONS_MAX_NEW_TOKENS),
                                                  (caption.MOUTH_PROMPT, caption.MOUTH_MAX_NEW_TOKENS)]
    assert model.prompts[0][2] == model.prompts[1][2]          # the same frames object for both

    out = json.loads((video.sidecars / "actions.json").read_text())
    assert out["version"] == "1" and out["model"] == caption.MODEL
    assert out["prompts"] == {"actions": caption.ACTIONS_PROMPT, "mouth": caption.MOUTH_PROMPT}
    c1 = out["clips"]["1"]
    assert c1["raw_actions"] == "cat licking, cat licking" and c1["phrases"] == ["cat licking"]
    assert c1["subjects"] == ["cat"] and c1["mouth"] == {"yes": True, "who": "cat"}
    assert c1["derived"] == ["cat singing along to music"] and c1["raw_mouth"].startswith("yes")
    assert out["clips"]["0"]["mouth"] == {"yes": True, "who": "man"}


def test_stage_talking_note_with_a_transcript_and_unknown_mouth(con, staged):
    video, _ = staged
    model = ScriptedCaptioner(["man waving", "dog running", "dog running"], ["yes", "", "yes"])
    stage = ActionsStage()
    stage.model = model
    stage.run(con, video)
    rows = {r["idx"]: (r["actions"], r["mouth"]) for r in con.execute("SELECT idx, actions, mouth FROM clips")}
    assert rows[0] == ("man waving, someone talking", 1)
    assert rows[1] == ("dog running", None)                    # empty mouth reply: unknown
    assert rows[2] == ("dog running", 1)                       # yes, but no transcript and no music


def test_stage_without_an_audio_sidecar_adds_no_singing_note(con, staged):
    video, _ = staged
    (video.sidecars / "audio.json").unlink()
    stage = ActionsStage()
    stage.model = ScriptedCaptioner(["a b"] * 3, ["yes, the cat"] * 3)
    stage.run(con, video)
    assert [r[0] for r in con.execute("SELECT actions FROM clips ORDER BY idx")] \
        == ["a b, cat talking", "a b", "a b"]


@needs_ffmpeg
def test_ingest_runs_the_stage_and_old_library_gets_it_through_the_command(  # noqa: F811
        library, config_file, fake_captioner, fake_embedder, capsys):
    cfg, con = library
    a, b, c = video_ids(con)
    assert {r[0] for r in con.execute("SELECT actions FROM clips")} == {"dog running, woman singing"}
    assert {r[0] for r in con.execute("SELECT mouth FROM clips")} == {0}
    sha = con.execute("SELECT sha256 FROM videos WHERE id=?", (a,)).fetchone()[0]
    assert json.loads((cfg.folders.sidecars / sha / "actions.json").read_text())["clips"]["0"]["phrases"] \
        == ["dog running", "woman singing"]
    assert len(fake_captioner.action_calls) == 3 == len(fake_captioner.mouth_calls) \
        and len(fake_captioner.action_calls) == 3

    # as if ingested before the stage existed
    con.execute("DELETE FROM video_stages WHERE stage='actions'")
    con.execute("UPDATE clips SET actions=NULL, mouth=NULL")
    assert out_of_date(con)["actions"] == [a, b, c]
    assert out_of_date(con)["subjects"] == [] and out_of_date(con)["embed"] == []     # only actions
    fake_captioner.calls.clear(); fake_embedder.calls.clear(); fake_captioner.action_calls.clear()
    assert main(["-c", str(config_file), "status"]) == 0
    assert "actions 3" in capsys.readouterr().out
    assert main(["-c", str(config_file), "actions", "--limit", "2"]) == 0
    assert "actions for 2 video(s)" in capsys.readouterr().out
    assert out_of_date(con)["actions"] == [c]
    assert fake_captioner.calls == [] and fake_embedder.calls == []                   # nothing else redone
    assert len(fake_captioner.action_calls) == 2
    r = Ingest(cfg, con).upgrade()
    assert r.stages == {"actions": 1} and out_of_date(con)["actions"] == []


@needs_ffmpeg
def test_redoing_audio_or_transcription_makes_actions_stale(library):          # noqa: F811
    cfg, con = library
    a, b, c = video_ids(con)
    age(con, "audio", [b])
    assert out_of_date(con)["actions"] == [b]
    assert out_of_date(con)["embed"] == [b]
    r = Ingest(cfg, con).upgrade()
    assert r.stages == {"audio": 1, "actions": 1, "embed": 1}
    assert out_of_date(con)["actions"] == []


@needs_ffmpeg
def test_a_failing_actions_stage_fails_the_file_like_subjects(library, fake_captioner):  # noqa: F811
    cfg, con = library
    a = video_ids(con)[0]
    con.execute("DELETE FROM video_stages WHERE stage='actions' AND video_id=?", (a,))
    orig = fake_captioner.caption

    def boom(images, fps, prompt=None, max_new_tokens=None):
        if prompt == caption.ACTIONS_PROMPT:
            raise RuntimeError("model failed")
        return orig(images, fps, prompt=prompt, max_new_tokens=max_new_tokens)

    fake_captioner.caption = boom
    r = Ingest(cfg, con).backfill("actions")
    assert (r.done, r.failed) == (0, 1)
    assert out_of_date(con)["actions"] == [a]                  # tried again on the next run
    fake_captioner.caption = orig
    assert Ingest(cfg, con).backfill("actions").done == 1


# ------------------------------------------------------------------ search

def with_actions(con, cid, text):
    con.execute("UPDATE clips SET actions=? WHERE id=?", (text, cid))


def test_strong_match_is_found_despite_the_cutoff_and_carries_actions(con):
    add_clip(con, add_video(con, "a.mp4"), 0, vec_text="q0", transcript="aaa")          # best cosine
    weak = add_clip(con, add_video(con, "b.mp4"), 0, vec_text="y1", transcript="bbb")  # cosine ~0
    with_actions(con, weak, "man waving, dog running")
    s = Searcher(con, keyword_mode="never")
    assert weak not in ids(s.search("q0"))
    res = s.search("dog running")
    assert ids(res) == [weak] and res[0].actions == ["man waving", "dog running"]
    assert res[0].ranks["action"] == 1 and "action" in s.timings
    assert res[0].to_dict()["actions"] == ["man waving", "dog running"]
    assert Searcher(con, keyword_mode="never").search("q0", limit=5)[0].ranks["action"] is None


def test_weak_match_takes_part_in_the_ranking_but_not_the_cutoff_exemption(con):
    add_clip(con, add_video(con, "a.mp4"), 0, vec_text="q0", transcript="aaa")
    weak = add_clip(con, add_video(con, "b.mp4"), 0, vec_text="y1", transcript="bbb")
    with_actions(con, weak, "cat running")                    # the verb matches, the subject does not
    s = Searcher(con, keyword_mode="never")
    assert weak not in ids(s.search("dog running"))           # cut off: weak
    shown = {r.clip_id: r for r in s.search("dog running", all_matches=True)}
    assert shown[weak].ranks["action"] == 1


def test_forms_of_the_verb_and_synonyms_match(con):
    cid = add_clip(con, add_video(con, "a.mp4"), 0, vec_text="y1", transcript="zzz")
    with_actions(con, cid, "kitten singing, man eating")
    for q in ("cat sings", "cats singing", "a cat that sang", "cat sing", "kitten sing"):
        res = Searcher(con, keyword_mode="never").search(q)
        assert ids(res) == [cid] and res[0].ranks["action"] == 1, q
    assert ids(Searcher(con, keyword_mode="never").search("cat dancing")) == []
    with_actions(con, cid, "woman dancing")
    for q in ("woman dances", "woman dance", "a woman who was dancing"):
        assert ids(Searcher(con, keyword_mode="never").search(q)) == [cid], q
    with_actions(con, cid, "dog running")
    assert ids(Searcher(con, keyword_mode="never").search("dog ran")) == [cid]
    with_actions(con, cid, "person holding cat")
    assert ids(Searcher(con, keyword_mode="never").search("person holds a cat")) == [cid]


def test_action_retriever_works_in_every_keyword_mode(con):
    cid = add_clip(con, add_video(con, "a.mp4"), 0, vec_text="y1", transcript="zzz")
    with_actions(con, cid, "dog running")
    for mode in ("quoted", "always", "never"):
        assert ids(Searcher(con, keyword_mode=mode).search("dog running")) == [cid], mode


def test_action_ranking_orders_strong_then_count_then_position(con):
    def clip(name, text):
        cid = add_clip(con, add_video(con, name), 0, vec_text="y1", transcript=name)
        with_actions(con, cid, text)
        return cid

    strong_late = clip("a.mp4", "man waving, dog running")
    strong_early = clip("b.mp4", "dog running, man waving")
    strong_two = clip("c.mp4", "dog running, man waving, black dog running")
    weak_two = clip("d.mp4", "cat running, bird running")
    weak_early = clip("e.mp4", "cat running, man waving")
    weak_late = clip("f.mp4", "man waving, cat running")
    clip("g.mp4", "dog sleeping")                              # no verb match
    s = Searcher(con, keyword_mode="never")
    ranked, strong = s._action_ranking(con, "dog running", None)
    assert ranked == [strong_two, strong_early, strong_late, weak_two, weak_early, weak_late]
    assert strong == {strong_two, strong_early, strong_late}
    assert s._action_ranking(con, "dog running", "fr") == ([], set())          # language filter
    assert s._action_ranking(con, "the", None) == ([], set())


def test_action_hit_only_for_visible_videos_and_null_actions_ignored(con):
    orig = add_clip(con, add_video(con, "a.mp4"), 0, vec_text="y1", transcript="aaa")
    dup = add_clip(con, add_video(con, "b.mp4", duplicate_of=1), 0, vec_text="y1", transcript="bbb")
    gone = add_clip(con, add_video(con, "c.mp4", status="failed"), 0, vec_text="y1", transcript="ccc")
    add_clip(con, add_video(con, "d.mp4"), 0, vec_text="y1", transcript="ddd")      # actions NULL
    for cid in (orig, dup, gone):
        with_actions(con, cid, "dog running")
    assert ids(Searcher(con).search("dog running")) == [orig]


def test_action_off_in_eval_style_retriever_sets_and_no_action_leaves_ranking(con):
    cid = add_clip(con, add_video(con, "a.mp4"), 0, vec_text="y1", transcript="zzz")
    with_actions(con, cid, "dog running")
    s = Searcher(con)
    s.retrievers = frozenset({"vector", "keyword"})
    assert ids(s.search("dog running")) == []
    assert s.timings["action"] >= 0
    plain = add_clip(con, add_video(con, "b.mp4"), 0, vec_text="q0", transcript="qqq")
    res = Searcher(con).search("q0")
    assert ids(res)[0] == plain and res[0].ranks["action"] is None


def test_default_weight_and_merge_includes_action(con):
    s = Searcher(con)
    assert s.weights["action"] == 0.1 and s.weights["subject"] == 0.2
    rows = s._merge([1], [], [], action=[1])
    assert rows[0].score == pytest.approx(1 / 61 + 0.1 / 61) and rows[0].ranks["action"] == 1
