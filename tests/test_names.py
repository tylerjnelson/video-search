"""Named things: tag normalisation, reply parsing, matching, the migration, both stages
(sidecars, columns, dependencies, back-fill, the command) and the names retriever."""

import json
import shutil
import sqlite3
from pathlib import Path

import numpy as np
import pytest
import sqlite_vec

from videosearch import db, names
from videosearch.cli import main
from videosearch.ingest import CharactersStage, Ingest, NamesStage, Video, default_stages, out_of_date
from videosearch.search import RRF_K, Searcher
from test_search import add_clip, add_video, con, ids  # noqa: F401  (con is a fixture)
from test_service import cfg, lib, make_client  # noqa: F401  (fixtures)
from test_upgrade import env, library, video_ids  # noqa: F401  (fixtures)

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


# ------------------------------------------------------------------ tagger tags

@pytest.mark.parametrize("tag, want", [
    ("zorblat_(quux_quest)", ["zorblat", "quux quest"]),
    ("Zorblat_(Quux_Quest)", ["zorblat", "quux quest"]),
    ("zorblat_\\(quux_quest\\)", ["zorblat", "quux quest"]),              # escaped parentheses
    ("zorblat", ["zorblat"]),
    ("zorblat_flarn", ["zorblat flarn"]),
    ("zorblat_(quux_quest)_(extra)", ["zorblat", "quux quest", "extra"]),
    ("zorblat_(zorblat)", ["zorblat"]),                                      # no duplicates
    ("(quux_quest)", ["quux quest"]),
    ("zorblat,_flarn", ["zorblat flarn"]),                                   # a comma would split the stored list
    ("", []),
])
def test_normalize_tag(tag, want):
    assert names.normalize_tag(tag) == want


def test_summarise_characters_keeps_the_confident_ones_and_stores_the_likely_ones():
    stored, kept = names.summarise_characters({
        "zorblat_(quux_quest)": [0.95, 0.9, 0.4],
        "flarn_(quux_quest)": [0.6, 0.55, 0.1],
        "wibble": [0.3, 0.2],
        "exact": [0.85, 0.1],
    })
    assert stored == {"zorblat_(quux_quest)": {"max": 0.95, "frames": 2},
                      "flarn_(quux_quest)": {"max": 0.6, "frames": 2},
                      "exact": {"max": 0.85, "frames": 1}}
    assert kept == ["zorblat_(quux_quest)", "exact"]                          # 0.85 itself is kept
    assert names.CHARACTER_MIN == 0.85 and names.STORE_MIN == 0.5


def test_characters_from_tags_dedupes_across_tags():
    assert names.characters_from_tags(["zorblat_(quux_quest)", "flarn_(quux_quest)"]) \
        == ["zorblat", "quux quest", "flarn"]
    assert names.characters_from_tags([]) == []


# ------------------------------------------------------------------ names reply

@pytest.mark.parametrize("raw, want", [
    ("Zorblat, Flarn logo", ["zorblat", "flarn logo"]),
    ("none", []),
    ("None.", []),
    ("'none'", []),
    ("", []),
    (None, []),
    ("Zorblat from Quux Quest", ["zorblat", "quux quest"]),
    ("zorblat from quux quest, flarn logo", ["zorblat", "quux quest", "flarn logo"]),
    ("Zorblat, zorblat, ZORBLAT.", ["zorblat"]),                              # a looping reply
    ("'Zorblat', \"Quux Quest\".", ["zorblat", "quux quest"]),
    ("@abc.def, #quuxquest, zorblat", ["zorblat"]),
    ("user_123, abc.def, zorblat", ["zorblat"]),                              # handles
    ("see example.com, https://example.com/x, zorblat", ["zorblat"]),         # URLs
    ("one two three four five six seven, zorblat", ["zorblat"]),               # over 6 words
    ("one two three four five six, zorblat", ["one two three four five six", "zorblat"]),
    ("Zorblat\nFlarn logo", ["zorblat", "flarn logo"]),
    ("zorblat, none, flarn", ["zorblat", "flarn"]),
    ("zorblat from quux quest, flarn from quux quest", ["zorblat", "quux quest", "flarn"]),
])
def test_parse_reply(raw, want):
    assert names.parse_reply(raw) == want


def test_parse_reply_caps_the_list():
    reply = ", ".join(f"name{chr(97 + i)}x" for i in range(20))
    got = names.parse_reply(reply)
    assert len(got) == names.MAX_NAMES == 12 and got[0] == "nameax"


def test_the_prompt_uses_only_made_up_examples():
    assert "Zorblat from Quux Quest" in names.NAMES_PROMPT and "Flarn logo" in names.NAMES_PROMPT
    assert names.NAMER_MAX_NEW_TOKENS == 60 and names.NAMER_FRAMES == 3 and names.TAGGER_FRAMES == 8


def test_storage_helpers():
    assert names.join_entries(["a", "b c"]) == "a, b c"
    assert names.split_entries("a, b c") == ["a", "b c"]
    assert names.split_entries(None) == [] and names.split_entries("") == []
    assert names.combined("zorblat, flarn logo", "zorblat, quux quest") == ["zorblat", "flarn logo", "quux quest"]
    assert names.combined(None, None) == []
    assert names.combined("flarn logo", "zorblat", drawn=False) == ["flarn logo"]     # tagger needs drawn footage


@pytest.mark.parametrize("caption, subjects, drawn", [
    ("An anime girl waves at the camera.", "girl", True),
    ("A man walks along a bridge at night.", "anime character", True),
    ("Gameplay footage of a race.", None, True),
    ("An animated short about a zorblat.", "", True),
    ("A cartoon dog jumps.", "dog", True),
    ("A man walks along a bridge at night.", "man, bridge, road", False),
    ("People dance in a crowd.", "man, woman, dance", False),
    (None, None, False),
    ("A gamer's desk.", "desk", False),                                                # whole words only
])
def test_looks_drawn(caption, subjects, drawn):
    assert names.looks_drawn(caption, subjects) is drawn


# ------------------------------------------------------------------ matching

def match(entries, query, ignore=frozenset()):
    return names.match_entries(entries, names.words(query), ignore)


def test_full_match_ignores_word_order():
    m = match(["zorblat quux"], "quux zorblat dancing")
    assert m.full == 1 and m.partial == 0 and m.covered == {0, 1}
    assert match(["zorblat"], "zorblat dancing").full == 1
    assert match(["zorblat quux"], "zorblat quux").full == 1


def test_whole_words_only():
    assert not match(["zorblat"], "zorblats dancing")
    assert not match(["zorblat"], "unzorblat")
    assert not match(["zorb"], "zorblat")


def test_partial_match_needs_a_multi_word_entry_and_a_specific_word():
    m = match(["zorblat quux"], "zorblat dancing")
    assert m.full == 0 and m.partial == 1 and m.covered == {0}
    assert not match(["zorblat"], "flarn dancing")                           # one word, no overlap
    assert not match(["ab quux"], "ab dancing")                               # shared word under 3 letters
    assert match(["flarn logo"], "the flarn dancing").partial == 1


def test_generic_words_never_match_on_their_own():
    for word in ("the", "from", "logo", "game", "video", "and", "of", "man", "woman", "character"):
        assert word in names.GENERIC
    assert not match(["flarn logo"], "a logo of a game")                      # only the generic word is shared
    assert not match(["logo"], "logo")                                        # an entry of generic words only
    assert not match(["video game"], "video game")
    assert match(["zorblat game"], "zorblat game").full == 1                  # still full with a specific word
    assert not match(["zorblat man"], "man walking")
    assert not match(["zorblat quux"], "zorblat dancing", ignore={"zorblat"})   # caller's stop words


def test_more_matches_rank_better():
    two = match(["zorblat", "quux quest"], "zorblat quux quest")
    one = match(["zorblat"], "zorblat quux quest")
    part = match(["zorblat quux"], "zorblat dancing")
    assert names.rank_key(two) < names.rank_key(one) < names.rank_key(part)
    wide = match(["zorblat quux flarn"], "zorblat dancing")
    wider = match(["zorblat quux flarn"], "zorblat quux dancing")
    assert names.rank_key(wider) < names.rank_key(wide)


# ------------------------------------------------------------------ migration

def test_migration_adds_names_and_characters_columns(tmp_path):
    path = tmp_path / "old.db"
    raw = sqlite3.connect(path, isolation_level=None)
    raw.enable_load_extension(True)
    sqlite_vec.load(raw)
    for version in range(10):                        # a database from before the columns
        raw.executescript(f"BEGIN;\n{db.MIGRATIONS[version]}\nPRAGMA user_version = {version + 1};\nCOMMIT;")
    raw.execute("INSERT INTO videos(sha256, path, orig_name, size, mtime) VALUES ('s', 'p', 'n.mp4', 1, 0)")
    raw.execute("INSERT INTO clips(video_id, idx, start_s, end_s, caption) VALUES (1, 0, 0, 1, 'a red box')")
    raw.close()

    con = db.connect(path)
    assert db.schema_version(con) == db.SCHEMA_VERSION >= 11
    assert {"names", "characters"} <= {r[1] for r in con.execute("PRAGMA table_info(clips)")}
    assert tuple(con.execute("SELECT names, characters FROM clips").fetchone()) == (None, None)
    con.execute("UPDATE clips SET names='zorblat, quux quest', characters='flarn'")
    assert tuple(con.execute("SELECT names, characters FROM clips").fetchone()) == ("zorblat, quux quest", "flarn")
    assert con.execute("SELECT rowid FROM clips_fts WHERE clips_fts MATCH 'red'").fetchall()   # indexes intact
    assert not con.execute("SELECT rowid FROM clips_fts WHERE clips_fts MATCH 'zorblat'").fetchall()   # not indexed
    con.close()


# ------------------------------------------------------------------ stages

def test_stages_are_registered_with_their_own_model_groups():
    stages = default_stages()
    order = [s.name for s in stages]
    by = {s.name: s for s in stages}
    assert order.index("actions") + 1 == order.index("characters") == order.index("embed") - 1
    assert order.index("caption") + 1 == order.index("names")      # one 8B load serves both
    for name, group in (("characters", "tagger"), ("names", "namer")):
        assert by[name].backfillable and by[name].version == "1"
        assert by[name].needs == ("segment",) and by[name].model_group == group
        assert name not in (by["embed"].needs or ())                          # not part of the embedding text
    assert by["caption"].model_group == by["names"].model_group == "namer"
    assert by["characters"].model_group not in ("namer", by["subjects"].model_group)


@pytest.fixture
def staged(con, tmp_path, monkeypatch):
    """A video with three clips; frames are faked so no ffmpeg runs."""
    decodes = []
    monkeypatch.setattr("videosearch.frames.clip_frames",
                        lambda path, s, e, n, side: (decodes.append((s, e, n, side)),
                                                     [np.zeros((4, 4, 3), np.uint8)] * n)[1])
    vid = add_video(con, "a.mp4")
    for i in range(3):
        add_clip(con, vid, i, vec_text="y1", start=float(i), end=float(i + 1))
    side = tmp_path / "sc"
    side.mkdir()
    return Video(vid, Path("/lib/a.mp4"), "sha-a.mp4", side), decodes


def test_characters_stage_stores_columns_and_sidecar(con, staged, fake_character_tagger):
    video, decodes = staged
    stage = CharactersStage()
    stage.load()
    stage.run(con, video)
    assert [r[0] for r in con.execute("SELECT characters FROM clips ORDER BY idx")] == ["zorblat, quux quest"] * 3
    assert decodes == [(float(i), float(i + 1), 8, 768) for i in range(3)]
    assert fake_character_tagger.calls == [8, 8, 8]
    out = json.loads((video.sidecars / "characters.json").read_text())
    assert out["version"] == "1" and out["model"] == "SmilingWolf/wd-eva02-large-tagger-v3"
    assert out["character_min"] == 0.85 and out["store_min"] == 0.5
    c0 = out["clips"]["0"]
    assert c0["kept"] == ["zorblat_(quux_quest)"] and c0["characters"] == ["zorblat", "quux quest"]
    assert c0["tags"] == {"zorblat_(quux_quest)": {"max": 0.95, "frames": 2},
                          "flarn_(quux_quest)": {"max": 0.6, "frames": 2}}


def test_characters_stage_with_nothing_found_stores_an_empty_string(con, staged, fake_character_tagger):
    video, _ = staged
    fake_character_tagger.probs = {"wibble": [0.2]}
    stage = CharactersStage()
    stage.load()
    stage.run(con, video)
    assert {r[0] for r in con.execute("SELECT characters FROM clips")} == {""}      # run, but nothing: not NULL
    assert json.loads((video.sidecars / "characters.json").read_text())["clips"]["1"]["tags"] == {}


def test_names_stage_stores_columns_and_sidecar(con, staged, fake_namer):
    video, decodes = staged
    fake_namer.reply = "Zorblat from Quux Quest, Flarn logo, zorblat, none"
    stage = NamesStage()
    stage.load()
    stage.run(con, video)
    assert {r[0] for r in con.execute("SELECT names FROM clips")} == {"zorblat, quux quest, flarn logo"}
    assert decodes == [(float(i), float(i + 1), 3, 1024) for i in range(3)]
    assert fake_namer.calls == [3, 3, 3]
    out = json.loads((video.sidecars / "names.json").read_text())
    assert out["version"] == "1" and out["model"] == names.NAMER_MODEL
    assert out["prompt"] == names.NAMES_PROMPT and out["max_new_tokens"] == 60
    assert out["clips"]["2"] == {"raw": "Zorblat from Quux Quest, Flarn logo, zorblat, none",
                                 "names": ["zorblat", "quux quest", "flarn logo"]}


def test_names_stage_with_a_none_reply_stores_an_empty_string(con, staged, fake_namer):
    video, _ = staged
    fake_namer.reply = "none"
    stage = NamesStage()
    stage.load()
    stage.run(con, video)
    assert {r[0] for r in con.execute("SELECT names FROM clips")} == {""}


@needs_ffmpeg
def test_ingest_runs_both_stages_and_old_library_gets_them_through_the_command(  # noqa: F811
        library, config_file, fake_character_tagger, fake_namer, fake_captioner, fake_embedder, capsys):
    cfg, con = library
    a, b, c = video_ids(con)
    assert {r[0] for r in con.execute("SELECT names FROM clips")} == {"zorblat, quux quest, flarn logo"}
    assert {r[0] for r in con.execute("SELECT characters FROM clips")} == {"zorblat, quux quest"}
    sha = con.execute("SELECT sha256 FROM videos WHERE id=?", (a,)).fetchone()[0]
    assert (cfg.folders.sidecars / sha / "names.json").exists()
    assert (cfg.folders.sidecars / sha / "characters.json").exists()
    assert len(fake_namer.calls) == 3 == len(fake_character_tagger.calls)

    # as if ingested before the stages existed
    con.execute("DELETE FROM video_stages WHERE stage IN ('names', 'characters')")
    con.execute("UPDATE clips SET names=NULL, characters=NULL")
    stale = out_of_date(con)
    assert stale["characters"] == [a, b, c] and stale["names"] == [a, b, c]
    assert stale["actions"] == [] and stale["embed"] == []                             # only these two
    fake_captioner.calls.clear(); fake_embedder.calls.clear()
    fake_namer.calls.clear(); fake_character_tagger.calls.clear()
    assert main(["-c", str(config_file), "status"]) == 0
    assert "names 3, subjects 0, actions 0, characters 3" in capsys.readouterr().out

    assert main(["-c", str(config_file), "names", "--limit", "2"]) == 0
    out = capsys.readouterr().out
    assert "characters for 2 video(s)" in out and "names for 2 video(s)" in out
    assert out.index("characters for") < out.index("names for")                      # characters first
    assert out_of_date(con)["characters"] == [c] and out_of_date(con)["names"] == [c]
    assert len(fake_namer.calls) == 2 == len(fake_character_tagger.calls)
    assert fake_captioner.calls == [] and fake_embedder.calls == []                   # nothing else redone

    r = Ingest(cfg, con).upgrade()
    assert r.stages == {"characters": 1, "names": 1}
    assert out_of_date(con)["names"] == [] and out_of_date(con)["characters"] == []


@needs_ffmpeg
def test_redoing_segmentation_makes_both_stale_but_audio_does_not(library):         # noqa: F811
    cfg, con = library
    a = video_ids(con)[0]
    con.execute("DELETE FROM video_stages WHERE stage='audio' AND video_id=?", (a,))
    assert out_of_date(con)["names"] == [] and out_of_date(con)["characters"] == []


@needs_ffmpeg
def test_a_failing_names_stage_fails_the_file_and_is_tried_again(library, fake_namer):   # noqa: F811
    cfg, con = library
    a = video_ids(con)[0]
    con.execute("DELETE FROM video_stages WHERE stage='names' AND video_id=?", (a,))
    orig = fake_namer.name

    def boom(images, prompt=None, max_new_tokens=None):
        raise RuntimeError("model failed")

    fake_namer.name = boom
    r = Ingest(cfg, con).backfill("names")
    assert (r.done, r.failed) == (0, 1)
    assert out_of_date(con)["names"] == [a]
    fake_namer.name = orig
    assert Ingest(cfg, con).backfill("names").done == 1


def test_command_stops_before_names_when_characters_stopped(config_file, monkeypatch, capsys):
    from videosearch.ingest import BackfillResult

    ran = []

    def fake_backfill(self, stage, limit=None):
        ran.append(stage)
        r = BackfillResult(1)
        r.stopped = "interrupted"
        return r

    monkeypatch.setattr(Ingest, "backfill", fake_backfill)
    assert main(["-c", str(config_file), "names"]) == 0
    assert ran == ["characters"]
    assert "stopped early" in capsys.readouterr().out


# ------------------------------------------------------------------ retriever

def with_names(con, cid, names_text=None, characters=None):
    """Store names and characters; a clip given characters is described as drawn footage, as
    the search uses the tagger's characters only there."""
    con.execute("UPDATE clips SET names=?, characters=? WHERE id=?", (names_text, characters, cid))
    if characters:
        con.execute("UPDATE clips SET subjects='anime character' WHERE id=?", (cid,))


def weak_clip(con, name="b.mp4", **kw):
    return add_clip(con, add_video(con, name), 0, vec_text="y1", transcript=name)


def test_full_match_is_found_despite_the_cutoff_and_carries_names(con):
    add_clip(con, add_video(con, "a.mp4"), 0, vec_text="q0", transcript="aaa")          # best cosine
    weak = weak_clip(con)                                                              # cosine ~0
    with_names(con, weak, "zorblat quux, flarn logo", "zorblat")
    s = Searcher(con, keyword_mode="never")
    assert weak not in ids(s.search("q0"))
    res = s.search("quux zorblat dancing")                                              # any order
    assert ids(res) == [weak]
    assert res[0].names == ["zorblat quux", "flarn logo", "zorblat"]                    # names, then characters, no repeats
    assert res[0].ranks["names"] == 1 and "names" in s.timings
    assert res[0].to_dict()["names"] == ["zorblat quux", "flarn logo", "zorblat"]
    assert Searcher(con, keyword_mode="never").search("q0", limit=5)[0].ranks["names"] is None


def test_characters_column_matches_too(con):
    cid = weak_clip(con)
    with_names(con, cid, None, "zorblat, quux quest")
    res = Searcher(con, keyword_mode="never").search("zorblat")
    assert ids(res) == [cid] and res[0].names == ["zorblat", "quux quest"]


def test_partial_match_ranks_but_is_not_exempt_from_the_cutoff(con):
    add_clip(con, add_video(con, "a.mp4"), 0, vec_text="q0", transcript="aaa")
    weak = weak_clip(con)
    with_names(con, weak, "zorblat quux")
    s = Searcher(con, keyword_mode="never")
    assert weak not in ids(s.search("zorblat dancing"))
    shown = {r.clip_id: r for r in s.search("zorblat dancing", all_matches=True)}
    assert shown[weak].ranks["names"] == 1


def test_generic_words_alone_find_nothing(con):
    cid = weak_clip(con)
    with_names(con, cid, "flarn logo, video game")
    s = Searcher(con, keyword_mode="never")
    assert ids(s.search("a logo of a video game")) == []
    assert s._names_ranking(con, "the logo", None) == ([], set())


def test_names_ranking_orders_full_then_count_then_words(con):
    def clip(name, text):
        cid = weak_clip(con, name)
        with_names(con, cid, text)
        return cid

    two = clip("a.mp4", "zorblat, quux quest")
    one = clip("b.mp4", "zorblat")
    part_two = clip("c.mp4", "zorblat flarn quux")
    part_one = clip("d.mp4", "zorblat flarn")
    clip("e.mp4", "flarn")                                                              # nothing in common
    s = Searcher(con, keyword_mode="never")
    ranked, full = s._names_ranking(con, "zorblat quux quest", None)
    assert ranked == [two, one, part_two, part_one]
    assert full == {two, one}
    assert s._names_ranking(con, "zorblat quux quest", "fr") == ([], set())          # language filter


def test_tagger_characters_count_only_on_drawn_footage(con):
    drawn = weak_clip(con, "a.mp4")
    real = weak_clip(con, "b.mp4")
    con.execute("UPDATE clips SET characters='zorblat', subjects='anime character' WHERE id=?", (drawn,))
    con.execute("UPDATE clips SET characters='zorblat', names='flarn', subjects='man, bridge', "
                "caption='A man walks across a bridge.' WHERE id=?", (real,))
    s = Searcher(con, keyword_mode="never")
    assert s._names_ranking(con, "zorblat", None)[0] == [drawn]
    shown = {r.clip_id: r for r in s.search("zorblat flarn", all_matches=True)}
    assert shown[drawn].names == ["zorblat"] and shown[real].names == ["flarn"]


def test_names_hit_only_for_visible_videos_and_null_ignored(con):
    orig = add_clip(con, add_video(con, "a.mp4"), 0, vec_text="y1", transcript="aaa")
    dup = add_clip(con, add_video(con, "b.mp4", duplicate_of=1), 0, vec_text="y1", transcript="bbb")
    gone = add_clip(con, add_video(con, "c.mp4", status="failed"), 0, vec_text="y1", transcript="ccc")
    add_clip(con, add_video(con, "d.mp4"), 0, vec_text="y1", transcript="ddd")           # names NULL
    for cid in (orig, dup, gone):
        with_names(con, cid, "zorblat")
    assert ids(Searcher(con).search("zorblat")) == [orig]


def test_names_retriever_works_in_every_keyword_mode(con):
    cid = weak_clip(con)
    with_names(con, cid, "zorblat")
    for mode in ("quoted", "always", "never"):
        assert ids(Searcher(con, keyword_mode=mode).search("zorblat")) == [cid], mode


def test_names_off_in_eval_style_retriever_sets(con):
    cid = weak_clip(con)
    with_names(con, cid, "zorblat")
    s = Searcher(con)
    s.retrievers = frozenset({"vector", "keyword"})
    assert ids(s.search("zorblat")) == []
    assert s.timings["names"] >= 0


def test_default_weight_and_merge_includes_names(con):
    s = Searcher(con)
    assert s.weights["names"] == 0.4
    rows = s._merge([1], [], [], names=[1])
    assert rows[0].score == pytest.approx(1 / 61 + 0.4 / 61) and rows[0].ranks["names"] == 1


# ------------------------------------------------------------------ API

def test_search_api_returns_names_and_the_factor(cfg, lib):          # noqa: F811
    con = db.connect(cfg.folders.db_path)
    con.execute("UPDATE clips SET names='zorblat quux', characters='zorblat', "
                "subjects='anime character' WHERE id=?", (lib.c0,))
    con.commit()
    con.close()
    client, _ = make_client(cfg)
    body = client.get("/api/search", params={"q": "quux zorblat"}).json()
    hit = next(r for r in body["results"] if r["clip_id"] == lib.c0)
    assert hit["names"] == ["zorblat quux", "zorblat"]
    assert hit["ranks"]["names"] == 1
    assert body["weights"]["names"] == 0.4


def test_a_query_that_is_only_a_name_ranks_its_clip_above_picture_matches(con):
    """The picture model does not know a character's name, so for a query that is only the name
    a full names match weighs like a tag; with other words in the query it stays a tie-breaker."""
    for i in range(25):     # clips whose vectors match the query words well, without the name
        add_clip(con, add_video(con, f"v{i}.mp4"), 0, vec_text=f"zorblat dancing w{i}",
                 transcript=f"clip {i}")
    named = weak_clip(con, "named.mp4")
    with_names(con, named, None, "zorblat")
    s = Searcher(con, keyword_mode="never")
    assert ids(s.search("zorblat"))[0] == named
    assert ids(s.search("the zorblat"))[0] == named                                   # stop words aside
    # more than a name: the names hit adds only the tie-breaker weight to the clip's score
    r = next(r for r in s.search("zorblat dancing", all_matches=True) if r.clip_id == named)
    assert r.ranks["names"] == 1
    assert abs(r.score - (1.0 / (RRF_K + r.ranks["vector"]) + 0.4 / (RRF_K + 1))) < 1e-9
