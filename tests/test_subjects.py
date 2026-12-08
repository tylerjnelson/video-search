"""Clip subjects: the normaliser, the migration, the stage (and its back-fill) and the search
retriever."""

import json
import shutil
import sqlite3

import pytest
import sqlite_vec

from videosearch import caption, db, subjects
from videosearch.cli import main
from videosearch.ingest import Ingest, default_stages, out_of_date
from videosearch.search import Searcher, subject_terms
from test_caption import drop, make_video
from test_search import add_clip, add_video, con, ids  # noqa: F401  (con is a fixture)
from test_upgrade import age, env, library, video_ids  # noqa: F401  (fixtures)

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


# ------------------------------------------------------------------ normaliser

@pytest.mark.parametrize("raw, want", [
    ("cat, dog", ["cat", "dog"]),
    ("A Cat, The Dog.", ["cat", "dog"]),
    ("1. cat\n2. man\n3. sofa", ["cat", "man", "sofa"]),
    ("- cat\n- man", ["cat", "man"]),
    ("kitten, tabby, feline, kitty", ["cat"]),
    ("puppy, doggo, pup", ["dog"]),
    ("cats, dogs, buses, glasses, boxes, puppies", ["cat", "dog", "bus", "glass", "box", "dog"][:5]),
    ("glass, bus, grass", ["glass", "bus", "grass"]),
    ("children, kids, men, women", ["child", "man", "woman"]),
    ("bunny, guy, gentleman", ["rabbit", "man"]),
    ("Pokémon, Minecraft", ["pokemon", "minecraft"]),
    ("cat, cat, CAT", ["cat"]),
    ("cat,, ,dog,", ["cat", "dog"]),
    ("one two three four, cat", ["cat"]),                # more than 3 words
    ("x" * 40 + ", cat", ["cat"]),                       # over-long
    ("cat, dog, man, car, tree, house, boat", ["cat", "dog", "man", "car", "tree"]),
    ("object, floor, text, cat", ["cat"]),               # vague words
    ("game, video game, gameplay", ["video game"]),
    ("", []),
    (None, []),
])
def test_normalize_subjects(raw, want):
    assert subjects.normalize_subjects(raw) == want


def test_canonical():
    assert subjects.canonical("Kittens") == "cat"
    assert subjects.canonical("the dogs!") == "dog"
    assert subjects.canonical("black cats") == "black cat"
    assert subjects.canonical("class") == "class" and subjects.canonical("canvas") == "canvas"
    assert subjects.canonical("movies") == "movie" and subjects.canonical("babies") == "baby"
    assert subjects.canonical("  ") == "" and subjects.canonical("the") == ""
    assert subjects.canonical("a %_ cat") == "cat"          # no LIKE wildcards survive


def test_join_and_split_roundtrip():
    assert subjects.join_subjects(["cat", "video game"]) == "cat, video game"
    assert subjects.split_subjects("cat, video game") == ["cat", "video game"]
    assert subjects.split_subjects(None) == [] and subjects.split_subjects("") == []


def test_prompt_is_short_rules():
    assert caption.SUBJECTS_PROMPT.count("\n- ") >= 5 and caption.SUBJECTS_MAX_NEW_TOKENS <= 40


# ------------------------------------------------------------------ migration

def test_migration_adds_subjects_and_rebuilds_the_keyword_indexes(tmp_path):
    path = tmp_path / "old.db"
    con = sqlite3.connect(path, isolation_level=None)
    con.enable_load_extension(True)
    sqlite_vec.load(con)
    for version in range(db.SCHEMA_VERSION - 1):           # a database from before the column
        con.executescript(f"BEGIN;\n{db.MIGRATIONS[version]}\nPRAGMA user_version = {version + 1};\nCOMMIT;")
    con.execute("INSERT INTO videos(sha256, path, orig_name, size, mtime) VALUES ('s', 'p', 'n.mp4', 1, 0)")
    con.execute("INSERT INTO clips(video_id, idx, start_s, end_s, caption) VALUES (1, 0, 0, 1, 'a red box')")
    con.close()

    con = db.connect(path)
    assert db.schema_version(con) == db.SCHEMA_VERSION
    assert "subjects" in {r[1] for r in con.execute("PRAGMA table_info(clips)")}
    assert con.execute("SELECT subjects FROM clips").fetchone()[0] is None
    # the old text is still searchable, and subjects join the index through the triggers
    assert con.execute("SELECT rowid FROM clips_fts WHERE clips_fts MATCH 'red'").fetchall()
    con.execute("UPDATE clips SET subjects='cat, man' WHERE id=1")
    for table in ("clips_fts", "clips_fts_tri"):
        assert con.execute(f"SELECT rowid FROM {table} WHERE {table} MATCH 'cat'").fetchall()
    con.execute("UPDATE videos SET orig_name='z.mp4'")       # the file-name trigger still works
    assert con.execute("SELECT rowid FROM clips_fts WHERE clips_fts MATCH 'z'").fetchall()
    con.execute("DELETE FROM clips")
    assert not con.execute("SELECT rowid FROM clips_fts WHERE clips_fts MATCH 'cat'").fetchall()


# ------------------------------------------------------------------ stage

def test_stage_is_registered_after_caption_and_backfillable():
    stages = default_stages()
    names = [s.name for s in stages]
    assert names.index("caption") + 1 == names.index("subjects") < names.index("embed")
    by = {s.name: s for s in stages}
    assert by["subjects"].backfillable and by["subjects"].needs == ("segment",)
    assert by["subjects"].model_group == by["caption"].model_group is not None


@needs_ffmpeg
def test_ingest_stores_subjects_sidecar_and_fts(env, tmp_path, fake_captioner):  # noqa: F811
    cfg, con = env
    drop(make_video(tmp_path / "v.mp4"), cfg.folders.inbox)
    fake_captioner.subjects_text = "1. Kittens\n2. a gentleman\n3. sofa"
    Ingest(cfg, con).run()
    assert con.execute("SELECT subjects FROM clips").fetchone()[0] == "cat, man, sofa"
    assert len(fake_captioner.subject_calls) == 1 and len(fake_captioner.calls) == 1
    sha = con.execute("SELECT sha256 FROM videos").fetchone()[0]
    out = json.loads((cfg.folders.sidecars / sha / "subjects.json").read_text())
    assert out["clips"] == {"0": ["cat", "man", "sofa"]} and out["prompt"] == caption.SUBJECTS_PROMPT
    assert out["raw"] == {"0": fake_captioner.subjects_text}
    assert con.execute("SELECT version FROM video_stages WHERE stage='subjects'").fetchone()[0] == "1"
    assert con.execute("SELECT rowid FROM clips_fts WHERE clips_fts MATCH 'sofa'").fetchall()


@needs_ffmpeg
def test_one_model_load_for_caption_and_subjects(env, tmp_path, monkeypatch, fake_captioner):  # noqa: F811
    cfg, con = env
    loads = []
    monkeypatch.setattr("videosearch.caption.load_model", lambda: (loads.append(1), fake_captioner)[1])
    drop(make_video(tmp_path / "v.mp4"), cfg.folders.inbox)
    ing = Ingest(cfg, con)
    ing.run()
    assert loads == [1]
    assert ing._held is None                                  # freed at the end of the run


@needs_ffmpeg
def test_old_library_gets_subjects_through_upgrade_and_the_subjects_command(  # noqa: F811
        library, config_file, fake_captioner, fake_embedder, capsys):
    cfg, con = library
    a, b, c = video_ids(con)
    # as if ingested before the stage existed
    con.execute("DELETE FROM video_stages WHERE stage='subjects'")
    con.execute("UPDATE clips SET subjects=NULL")
    assert out_of_date(con)["subjects"] == [a, b, c]
    assert out_of_date(con)["caption"] == [] and out_of_date(con)["embed"] == []   # only subjects

    assert main(["-c", str(config_file), "status"]) == 0
    assert "subjects 3" in capsys.readouterr().out
    fake_captioner.calls.clear(); fake_embedder.calls.clear(); fake_captioner.subject_calls.clear()
    assert main(["-c", str(config_file), "subjects", "--limit", "2"]) == 0
    assert "subjects for 2 video(s)" in capsys.readouterr().out
    assert out_of_date(con)["subjects"] == [c]
    assert fake_captioner.calls == [] and fake_embedder.calls == []   # nothing else was redone
    assert len(fake_captioner.subject_calls) == 2

    r = Ingest(cfg, con).upgrade()
    assert r.stages == {"subjects": 1} and r.done == 1
    assert {s for (s,) in con.execute("SELECT subjects FROM clips")} == {"cat, man"}
    assert out_of_date(con)["subjects"] == []


@needs_ffmpeg
def test_subjects_command_takes_the_job_lock(library, config_file, capsys):  # noqa: F811
    from videosearch.joblock import JobLock

    cfg, con = library
    age(con, "subjects")
    held = JobLock(cfg.folders.data)
    held.acquire("upgrade")
    try:
        assert main(["-c", str(config_file), "subjects"]) != 0
    finally:
        held.release()
    capsys.readouterr()
    assert out_of_date(con)["subjects"] == video_ids(con)


# ------------------------------------------------------------------ search

def with_subjects(con, cid, text):
    con.execute("UPDATE clips SET subjects=? WHERE id=?", (text, cid))


def test_subject_terms():
    assert subject_terms("Kittens playing") == ["cat", "playing", "kittens playing"]
    assert subject_terms("a video of a cat") == ["cat"]
    assert subject_terms("cat video game") == ["cat", "video game"]   # "video" is filler, "game" is a synonym
    assert subject_terms("the") == [] and subject_terms("") == []


def test_a_subject_hit_is_not_exempt_from_the_cutoff(con):
    add_clip(con, add_video(con, "a.mp4"), 0, vec_text="q0", transcript="aaa")          # best cosine
    weak = add_clip(con, add_video(con, "b.mp4"), 0, vec_text="y1", transcript="bbb")  # cosine ~0
    with_subjects(con, weak, "cat, sofa")
    s = Searcher(con, keyword_mode="never")
    assert weak not in ids(s.search("q0"))                                # no subject hit: cut off
    assert weak not in ids(s.search("cat"))                               # a subject hit alone: cut off too
    res = s.search("cat", all_matches=True)                              # the vector lists the other clip too
    assert ids(res)[0] == weak and res[0].subjects == ["cat", "sofa"]
    assert {r.clip_id: r for r in res}[weak].ranks["subject"] == 1
    assert Searcher(con, keyword_mode="never").search("q0", limit=5)[0].ranks["subject"] is None


def test_subject_hit_works_in_every_keyword_mode_and_with_synonyms_and_plurals(con):
    cid = add_clip(con, add_video(con, "a.mp4"), 0, vec_text="y1", transcript="zzz")
    with_subjects(con, cid, "cat, man")
    for mode in ("quoted", "always", "never"):
        for q in ("cat", "kittens", "a tabby on the roof", "cats and dogs"):
            assert ids(Searcher(con, keyword_mode=mode).search(q, all_matches=True)) == [cid], (mode, q)
    assert Searcher(con).search("dog", all_matches=True)[0].ranks["subject"] is None   # a different subject


def test_subject_ranking_orders_by_matched_terms_then_position(con):
    base = dict(vec_text="y1")
    first = add_clip(con, add_video(con, "a.mp4"), 0, transcript="a1", **base)
    later = add_clip(con, add_video(con, "b.mp4"), 0, transcript="b1", **base)
    both = add_clip(con, add_video(con, "c.mp4"), 0, transcript="c1", **base)
    head = add_clip(con, add_video(con, "d.mp4"), 0, transcript="d1", **base)
    with_subjects(con, first, "cat, sofa, lamp")
    with_subjects(con, later, "sofa, lamp, cat")
    with_subjects(con, both, "lamp, cat, dog")
    with_subjects(con, head, "black cat")
    s = Searcher(con, keyword_mode="never")
    # the earlier the subject stands in the list the better; "black cat" counts as a cat
    assert s._subject_ranking(con, ["cat"], None) == [first, head, both, later]
    # two terms: the clip with both comes first
    assert s._subject_ranking(con, ["cat", "dog"], None)[0] == both
    assert s._subject_ranking(con, ["cat"], "fr") == []                    # language filter


def test_subject_match_is_exact_not_substring(con):
    cid = add_clip(con, add_video(con, "a.mp4"), 0, vec_text="y1", transcript="aaa")
    with_subjects(con, cid, "catalog, concat")
    s = Searcher(con, keyword_mode="never")
    assert s._subject_ranking(con, ["cat"], None) == []


def test_subject_hit_only_for_visible_videos(con):
    dup = add_clip(con, add_video(con, "d.mp4", status="duplicate"), 0, vec_text="y1", transcript="d")
    with_subjects(con, dup, "cat")
    assert Searcher(con).search("cat") == []


def test_no_subject_match_leaves_ranking_as_before(con):
    a = add_clip(con, add_video(con, "a.mp4"), 0, vec_text="q0", transcript="aaa")
    b = add_clip(con, add_video(con, "b.mp4"), 0, vec_text="q0 x1", transcript="bbb")
    with_subjects(con, a, "dog")
    s = Searcher(con, keyword_mode="never", min_similarity=-1.0, margin=5.0)
    assert ids(s.search("q0")) == [a, b]
    assert all(r.ranks["subject"] is None for r in s.search("q0"))


def test_subject_weight_is_a_default_and_fusion_adds_its_rrf_term(con):
    assert search_weights()["subject"] == 0.2
    a = add_clip(con, add_video(con, "a.mp4"), 0, vec_text="q0", transcript="aaa")
    with_subjects(con, a, "q0")
    s = Searcher(con, keyword_mode="never")
    (row,) = [r for r in s._merge([a], [], [], [a])]
    assert row.score == pytest.approx(1 / 61 + 0.2 / 61)


def search_weights():
    from videosearch import search
    return search.DEFAULT_WEIGHTS
