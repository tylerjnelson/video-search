"""Manual tags: normalisation, storage and sidecar, search retriever, API and CLI."""

import json
import sqlite3
from pathlib import Path

import pytest

from test_ingest import drop, media  # noqa: F401  (fixtures)
from test_search import Searcher, add_clip, add_video
from test_service import cfg, lib, make_client  # noqa: F401  (fixtures)
from videosearch import db, search, tags
from videosearch.cli import main
from videosearch.ingest import Ingest


@pytest.fixture
def con():
    con = db.connect(":memory:")
    yield con
    con.close()


# ------------------------------------------------------------------ normalisation

def test_normalize_trims_lowercases_collapses_dedupes_in_order():
    assert tags.normalize_tags(["  Song   Title ", "Inside Joke", "song title", "", "  "]) == \
        ["song title", "inside joke"]
    assert tags.normalize_tags("Zorblat,  zorblat , Two\tWords,,") == ["zorblat", "two words"]
    assert tags.normalize_tags(["a, b", "c"]) == ["a", "b", "c"]
    assert tags.normalize_tags(None) == [] and tags.normalize_tags("") == []


def test_normalize_limits():
    with pytest.raises(ValueError):
        tags.normalize_tags("x" * (tags.MAX_TAG_CHARS + 1))
    with pytest.raises(ValueError):
        tags.normalize_tags([f"t{i}" for i in range(tags.MAX_TAGS + 1)])
    with pytest.raises(ValueError):
        tags.normalize_tags([1])


def test_join_split_roundtrip():
    assert tags.join_tags(["a b", "c"]) == "a b, c"
    assert tags.join_tags([]) is None
    assert tags.split_tags("a b, c") == ["a b", "c"]
    assert tags.split_tags(None) == []


# ------------------------------------------------------------------ matching

def match(tag_list, query):
    return tags.match_tags(tag_list, tags.words(query), search.STOPWORDS)


def test_full_phrase_inside_query():
    assert match(["song title"], "cat singing Song Title loudly") == (True, {2, 3})
    assert match(["zorblat"], "a zorblat video") == (True, {1})
    assert match(["song title"], "title song")[0] is False       # word order matters for a full match


def test_partial_word_of_multiword_tag_is_weaker():
    full, covered = match(["inside joke phrase"], "joke")
    assert full is False and covered == {0}
    # one-word tags never match partially, and stop words never count
    assert match(["zorblat"], "zorblatting") == (False, set())
    assert match(["the big joke"], "the cat") == (False, set())


def test_no_match():
    assert match(["song title"], "dog") == (False, set())
    assert match([], "dog") == (False, set())
    assert match(["song title"], "") == (False, set())


# ------------------------------------------------------------------ storage

def test_migration_adds_tags_column_to_v7_database(tmp_path: Path):
    path = tmp_path / "old.db"
    raw = sqlite3.connect(path)
    raw.enable_load_extension(True)
    import sqlite_vec
    sqlite_vec.load(raw)
    for script in db.MIGRATIONS[:7]:
        raw.executescript(script)
    raw.execute("PRAGMA user_version = 7")
    raw.execute("INSERT INTO videos(sha256, path, orig_name, size, mtime) VALUES ('s','/p','n',1,0)")
    raw.commit()
    raw.close()
    con = db.connect(path)
    assert db.schema_version(con) == db.SCHEMA_VERSION
    assert con.execute("SELECT tags FROM videos").fetchone()[0] is None
    con.close()


def test_set_get_writes_sidecar(con, tmp_path):
    v = add_video(con, "a.mp4")
    assert tags.set_tags(con, tmp_path, v, " Song Title, joke ") == ["song title", "joke"]
    assert tags.get_tags(con, v) == ["song title", "joke"]
    side = json.loads((tmp_path / "sha-a.mp4" / "tags.json").read_text(encoding="utf-8"))
    assert side == {"tags": ["song title", "joke"]}
    tags.set_tags(con, tmp_path, v, [])
    assert tags.get_tags(con, v) == []
    assert tags.read_sidecar(tmp_path / "sha-a.mp4") == []
    assert tags.set_tags(con, tmp_path, 999, "x") is None and tags.get_tags(con, 999) is None


def test_duplicate_record_reads_and_writes_the_original(con, tmp_path):
    a = add_video(con, "a.mp4")
    c = add_video(con, "c.mp4", status="duplicate", duplicate_of=a)
    tags.set_tags(con, tmp_path, c, "shared")
    assert tags.get_tags(con, a) == ["shared"] and tags.get_tags(con, c) == ["shared"]


def test_restore_from_sidecar_only_fills_empty(con, tmp_path):
    v = add_video(con, "a.mp4")
    folder = tmp_path / "sha-a.mp4"
    folder.mkdir()
    (folder / "tags.json").write_text('{"tags": ["Kept Tag"]}', encoding="utf-8")
    assert tags.restore_from_sidecar(con, v, folder) == ["kept tag"]
    assert tags.get_tags(con, v) == ["kept tag"]
    con.execute("UPDATE videos SET tags='mine'")
    tags.restore_from_sidecar(con, v, folder)
    assert tags.get_tags(con, v) == ["mine"]
    (folder / "tags.json").write_text("not json", encoding="utf-8")
    assert tags.read_sidecar(folder) == []


def test_tags_survive_reingest_and_database_rebuild(config_file, media, tmp_path):
    from videosearch.config import ensure_folders, load_config
    cfg = load_config(config_file)
    ensure_folders(cfg)
    con = db.connect(cfg.folders.db_path)
    drop(media["red"], cfg.folders.inbox)
    Ingest(cfg, con).run()
    vid = con.execute("SELECT id FROM videos").fetchone()[0]
    tags.set_tags(con, cfg.folders.sidecars, vid, "song title, zorblat")

    # re-running stages on the library file keeps the tags
    con.execute("DELETE FROM video_stages WHERE video_id=?", (vid,))
    Ingest(cfg, con).backfill("embed")
    assert tags.get_tags(con, vid) == ["song title", "zorblat"]
    con.close()

    # a brand-new database: the file is registered again and gets its tags back
    fresh = db.connect(tmp_path / "fresh.db")
    drop(media["red"], cfg.folders.inbox)
    Ingest(cfg, fresh).run()
    new_id = fresh.execute("SELECT id FROM videos WHERE duplicate_of IS NULL").fetchone()[0]
    assert tags.get_tags(fresh, new_id) == ["song title", "zorblat"]
    fresh.close()


# ------------------------------------------------------------------ search

def tagged(con, name, tag_text, n_clips=1, **kw):
    v = add_video(con, name, **kw)
    con.execute("UPDATE videos SET tags=? WHERE id=?", (tag_text, v))
    return v, [add_clip(con, v, i, vec_text=f"unrelated {name} {i}", transcript=f"words {name} {i}")
               for i in range(n_clips)]


def test_tag_hit_beats_vector_and_is_not_cut(con):
    _, (t,) = tagged(con, "a.mp4", "zorblat quux")
    other = add_clip(con, add_video(con, "b.mp4"), 0, vec_text="cat singing loudly", transcript="la la")
    s = Searcher(con)
    res = s.search("cat singing zorblat quux")
    assert res[0].clip_id == t and res[0].ranks["tag"] == 1
    assert res[0].tags == ["zorblat quux"]
    assert res[0].similarity is not None                       # kept without passing the cutoff
    assert other in [r.clip_id for r in res]                   # the plain vector hit is still listed
    assert s.timings["tag"] >= 0
    assert "tag" in s.weights and s.weights["tag"] > s.weights["vector"]


def test_every_clip_of_a_tagged_video_gets_the_hit(con):
    v, clips = tagged(con, "a.mp4", "zorblat", n_clips=3)
    s = Searcher(con)
    res = s.search("zorblat", all_matches=True)
    assert len(res) == 1 and res[0].video_id == v
    hit = [res[0].ranks["tag"]] + [m.ranks["tag"] for m in res[0].more_matches]
    assert hit == [1, 1, 1]


def test_full_matches_rank_ahead_of_partial_and_by_coverage(con):
    _, (partial,) = tagged(con, "p.mp4", "big inside joke")
    _, (full,) = tagged(con, "f.mp4", "inside joke")
    _, (full2,) = tagged(con, "g.mp4", "joke")
    s = Searcher(con)
    res = s.search("an inside joke", all_matches=True)
    order = [r.clip_id for r in res if r.ranks["tag"]]
    assert order[0] == full                                   # 2 query words, full
    assert order.index(full) < order.index(full2) < order.index(partial)   # full before partial
    assert {r.clip_id: r.ranks["tag"] for r in res if r.ranks["tag"]} == {full: 1, full2: 2, partial: 3}
    # the partial hit still counts: one query word equals a word of the tag
    only = s.search("joke", all_matches=True)
    assert [r.clip_id for r in only if r.ranks["tag"]][0] == full2


def test_a_common_word_makes_no_partial_tag_match(con):
    _, (t,) = tagged(con, "t.mp4", "my flarn")
    # "flarn" appears in no clip's text; "quux" in every clip's transcript
    others = [add_clip(con, add_video(con, f"o{i}.mp4"), 0, vec_text="y1", transcript=f"quux talk {i}")
              for i in range(60)]
    con.execute("UPDATE videos SET tags='my quux' WHERE id=(SELECT video_id FROM clips WHERE id=?)", (others[0],))
    s = Searcher(con, keyword_mode="never")
    ranked = {r.clip_id: r.ranks["tag"] for r in s.search("a quux on a sofa", all_matches=True)}
    assert ranked.get(others[0]) is None                    # "quux" is in more than 3% of clips: no hit
    ranked = {r.clip_id: r.ranks["tag"] for r in s.search("a flarn on a sofa", all_matches=True)}
    assert ranked.get(t) == 1                               # "flarn" is rare: the partial hit counts
    ranked = {r.clip_id: r.ranks["tag"] for r in s.search("my quux", all_matches=True)}
    assert ranked.get(others[0]) == 1                       # a full match needs no rare word
    assert Searcher._common_words(con, ["quux", "flarn", "the"]) == {"quux"}


def test_untagged_hidden_and_filtered_videos_are_not_matched(con):
    tagged(con, "dup.mp4", "zorblat", status="pending")
    tagged(con, "de.mp4", "zorblat", speech="de")
    s = Searcher(con)
    assert [r.file_name for r in s.search("zorblat", all_matches=True)] == ["de.mp4"]   # not pending
    assert [r.file_name for r in s.search("zorblat", lang="de")] == ["de.mp4"]
    assert s.search("zorblat", lang="fr", all_matches=True) == []


def test_tag_retriever_can_be_switched_off(con):
    tagged(con, "a.mp4", "zorblat")
    s = Searcher(con)
    s.retrievers = frozenset({"vector"})
    assert all(r.ranks["tag"] is None for r in s.search("zorblat", all_matches=True))


# ------------------------------------------------------------------ API

def test_api_get_put_tags_and_search_result(cfg, lib):
    client, _ = make_client(cfg)
    assert client.get(f"/api/videos/{lib.a}/tags").json() == {"video_id": lib.a, "tags": []}
    r = client.put(f"/api/videos/{lib.a}/tags", json={"tags": "Song Title,  zorblat, song title"})
    assert r.status_code == 200 and r.json()["tags"] == ["song title", "zorblat"]
    r = client.put(f"/api/videos/{lib.a}/tags", json={"tags": [" Song Title ", "Joke"]})
    assert r.json()["tags"] == ["song title", "joke"]
    assert client.get(f"/api/videos/{lib.copy}/tags").json()["tags"] == ["song title", "joke"]
    assert (cfg.folders.sidecars / "sha-a.mp4" / "tags.json").is_file()

    res = client.get("/api/search", params={"q": "something song title"}).json()
    top = res["results"][0]
    assert top["video_id"] == lib.a and top["tags"] == ["song title", "joke"]
    assert top["ranks"]["tag"] == 1 and "tag" in res["timings_ms"]

    assert client.put(f"/api/videos/{lib.a}/tags", json={"tags": []}).json()["tags"] == []
    assert client.get(f"/api/videos/{lib.a}/tags").json()["tags"] == []


def test_api_tags_errors_and_guard(cfg, lib):
    client, _ = make_client(cfg)
    assert client.get("/api/videos/9999/tags").status_code == 404
    assert client.put("/api/videos/9999/tags", json={"tags": "x"}).status_code == 404
    assert client.put(f"/api/videos/{lib.a}/tags", json={"tags": "x" * 500}).status_code == 422
    assert client.put(f"/api/videos/{lib.a}/tags", json={"nope": 1}).status_code == 422
    r = client.put(f"/api/videos/{lib.a}/tags", json={"tags": "x"},
                   headers={"Origin": "http://evil.example"})
    assert r.status_code == 403


def test_manage_lists_carry_tags(cfg, lib):
    client, _ = make_client(cfg)
    client.put(f"/api/videos/{lib.a}/tags", json={"tags": "shared tag"})
    groups = client.get("/api/duplicates").json()["groups"]
    assert groups[0]["original"]["tags"] == ["shared tag"]
    assert groups[0]["copies"][0]["tags"] == ["shared tag"]


# ------------------------------------------------------------------ CLI

def test_cli_tags(cfg, lib, config_file, capsys):
    base = ["-c", str(config_file), "tags"]
    assert main([*base, "a.mp4"]) == 0
    assert capsys.readouterr().out.strip() == "(no tags)"
    assert main([*base, "a.mp4", "--set", "Song Title, zorblat"]) == 0
    assert capsys.readouterr().out.strip() == "song title, zorblat"
    assert main([*base, str(lib.a), "--add", "Joke", "--add", "zorblat", "--remove", "song title"]) == 0
    assert capsys.readouterr().out.strip() == "zorblat, joke"
    assert main([*base, "a.mp4"]) == 0
    assert capsys.readouterr().out.strip() == "zorblat, joke"
    assert main([*base, "a.mp4", "--set", ""]) == 0
    assert capsys.readouterr().out.strip() == "(no tags)"
    con = db.connect(cfg.folders.db_path)
    assert tags.get_tags(con, lib.a) == []
    con.close()


def test_cli_tags_unknown_and_ambiguous(cfg, lib, config_file, capsys):
    assert main(["-c", str(config_file), "tags", "nothere.mp4"]) == 2
    assert "no video" in capsys.readouterr().err
    assert main(["-c", str(config_file), "tags", "12345"]) == 2
    con = db.connect(cfg.folders.db_path)
    add_video(con, "a.mp4", path="/lib/sub/a.mp4")        # a second video with the same file name
    con.close()
    assert main(["-c", str(config_file), "tags", "a.mp4"]) == 2
    assert "use an id" in capsys.readouterr().err
