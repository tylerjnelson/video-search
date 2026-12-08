"""Confirmed queries ("this is the video I wanted"): storage, sidecar, search retriever, API, CLI."""

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from test_ingest import drop, media  # noqa: F401  (fixtures)
from test_search import Searcher, add_clip, add_video
from test_service import cfg, lib, make_client  # noqa: F401  (fixtures)
from conftest import FakeEmbedder
from videosearch import confirmed, db, embed
from videosearch.cli import main
from videosearch.ingest import Ingest


@pytest.fixture
def con():
    con = db.connect(":memory:")
    yield con
    con.close()


def qvec(text):
    return FakeEmbedder._vec(text)


def library(con):
    """Two videos with one clip each; neither is about the queries used below."""
    a = add_video(con, "a.mp4")
    ca = add_clip(con, a, 0, vec_text="unrelated alpha", transcript="alpha words")
    b = add_video(con, "b.mp4")
    cb = add_clip(con, b, 0, vec_text="red car turning left", transcript="beta words")
    return a, ca, b, cb


# ------------------------------------------------------------------ normalisation and matching

def test_norm_and_check_query():
    assert confirmed.norm("  Red   CAR\tturning ") == "red car turning"
    assert confirmed.check_query("  red   car ") == "red car"
    for bad in ("", "   ", None, 5, "x" * (confirmed.MAX_QUERY_CHARS + 1)):
        with pytest.raises(ValueError):
            confirmed.check_query(bad)


def test_blob_roundtrip_and_dimension_check():
    v = qvec("zorblat")
    blob = confirmed.to_blob(v)
    assert len(blob) == embed.DIMS * 4
    assert np.allclose(confirmed.from_blob(blob, embed.DIMS), v)
    assert confirmed.from_blob(None, embed.DIMS) is None
    assert confirmed.from_blob(blob[:-4], embed.DIMS) is None


def test_match_exact_first_then_by_cosine_and_threshold():
    rows = [
        {"norm": "cat singing zorblat", "vec": confirmed.to_blob(qvec("cat singing zorblat"))},
        {"norm": "singing cat", "vec": confirmed.to_blob(qvec("singing cat"))},      # same words
        {"norm": "cat eating", "vec": confirmed.to_blob(qvec("cat eating"))},         # one shared word
        {"norm": "cat singing", "vec": None},                                         # exact, no vector
    ]
    got = confirmed.match(rows, "cat singing", qvec("cat singing"), embed.DIMS)
    assert [(kind, i) for kind, i, _, _ in got] == [(0, 3), (1, 1)]    # exact first; others below MIN_SIM
    assert got[1][2] == pytest.approx(1.0, abs=1e-5)
    assert confirmed.match(rows, "cat singing", None, embed.DIMS)[0][:2] == (0, 3)   # no vector: exact only
    low = confirmed.match(rows, "cat singing", qvec("cat singing"), embed.DIMS, min_sim=0.7)
    assert [i for _, i, _, _ in low] == [3, 1, 0]                      # 0.82 passes a lower threshold


# ------------------------------------------------------------------ storage

def test_migration_adds_table_to_v8_database(tmp_path: Path):
    path = tmp_path / "old.db"
    raw = sqlite3.connect(path)
    raw.enable_load_extension(True)
    import sqlite_vec
    sqlite_vec.load(raw)
    for script in db.MIGRATIONS[:8]:
        raw.executescript(script)
    raw.execute("PRAGMA user_version = 8")
    raw.execute("INSERT INTO videos(sha256, path, orig_name, size, mtime) VALUES ('s','/p','n',1,0)")
    raw.commit()
    raw.close()
    con = db.connect(path)
    assert db.schema_version(con) == db.SCHEMA_VERSION == 10
    assert con.execute("SELECT COUNT(*) FROM confirmed_queries").fetchone()[0] == 0
    con.execute("INSERT INTO confirmed_queries(video_id, query, norm, created_at) VALUES (1,'q','q','t')")
    with pytest.raises(sqlite3.IntegrityError):                 # unique (video, norm)
        con.execute("INSERT INTO confirmed_queries(video_id, query, norm, created_at) VALUES (1,'Q','q','t')")
    con.execute("DELETE FROM videos WHERE id=1")                # cascades
    assert con.execute("SELECT COUNT(*) FROM confirmed_queries").fetchone()[0] == 0
    con.close()


def test_confirm_and_unconfirm(con, tmp_path):
    a, ca, _, _ = library(con)
    items = confirmed.confirm(con, tmp_path, a, "  Red  Car turning ", ca, qvec("red car turning"))
    assert [(i["query"], i["clip_id"], i["clip_idx"]) for i in items] == [("Red Car turning", ca, 0)]
    row = con.execute("SELECT norm, vec FROM confirmed_queries").fetchone()
    assert row["norm"] == "red car turning" and len(row["vec"]) == embed.DIMS * 4
    side = json.loads((tmp_path / "sha-a.mp4" / "confirmed.json").read_text(encoding="utf-8"))
    assert side["queries"][0]["query"] == "Red Car turning" and side["queries"][0]["clip_index"] == 0
    assert "vec" not in side["queries"][0] and side["queries"][0]["created_at"]

    # the same query again (other spelling) updates, never duplicates; an unknown clip is dropped
    items = confirmed.confirm(con, tmp_path, a, "red car TURNING", 99999, None)
    assert len(items) == 1 and items[0]["clip_id"] is None
    assert con.execute("SELECT vec FROM confirmed_queries").fetchone()["vec"] is not None   # kept

    assert confirmed.unconfirm(con, tmp_path, a, "RED CAR turning") == []
    assert confirmed.unconfirm(con, tmp_path, a, "never saved") == []
    assert confirmed.read_sidecar(tmp_path / "sha-a.mp4") == []
    assert confirmed.confirm(con, tmp_path, 999, "x") is None
    assert confirmed.unconfirm(con, tmp_path, 999, "x") is None and confirmed.list_confirmed(con, 999) is None
    with pytest.raises(ValueError):
        confirmed.confirm(con, tmp_path, a, " ")


def test_limit_per_video(con, tmp_path):
    a, *_ = library(con)
    for i in range(confirmed.MAX_PER_VIDEO):
        confirmed.confirm(con, tmp_path, a, f"query {i}")
    with pytest.raises(ValueError):
        confirmed.confirm(con, tmp_path, a, "one too many")
    confirmed.confirm(con, tmp_path, a, "query 3")              # an existing one still updates


def test_duplicate_record_uses_the_original(con, tmp_path):
    a, ca, _, _ = library(con)
    c = add_video(con, "c.mp4", status="duplicate", duplicate_of=a)
    confirmed.confirm(con, tmp_path, c, "zorblat", ca)
    assert [i["query"] for i in confirmed.list_confirmed(con, a)] == ["zorblat"]
    assert [i["query"] for i in confirmed.list_confirmed(con, c)] == ["zorblat"]
    assert con.execute("SELECT video_id FROM confirmed_queries").fetchone()[0] == a
    assert (tmp_path / "sha-a.mp4" / "confirmed.json").is_file()


def test_restore_from_sidecar(con, tmp_path):
    a, *_ = library(con)
    folder = tmp_path / "sha-a.mp4"
    folder.mkdir()
    (folder / "confirmed.json").write_text(json.dumps({"queries": [
        {"query": "Zorblat Quux", "clip_index": 1, "created_at": "2026-01-01T00:00:00Z"},
        {"query": "", "clip_index": 0}, ]}), encoding="utf-8")
    assert confirmed.restore_from_sidecar(con, a, folder) == 0          # one bad item spoils the file
    (folder / "confirmed.json").write_text(json.dumps({"queries": [
        {"query": "Zorblat Quux", "clip_index": 1, "created_at": "2026-01-01T00:00:00Z"}]}), encoding="utf-8")
    assert confirmed.restore_from_sidecar(con, a, folder) == 1
    row = con.execute("SELECT * FROM confirmed_queries").fetchone()
    assert (row["query"], row["norm"], row["clip_id"], row["clip_idx"], row["vec"], row["created_at"]) == \
        ("Zorblat Quux", "zorblat quux", None, 1, None, "2026-01-01T00:00:00Z")
    confirmed.restore_from_sidecar(con, a, folder)                      # again: no duplicates
    assert con.execute("SELECT COUNT(*) FROM confirmed_queries").fetchone()[0] == 1
    (folder / "confirmed.json").write_text("not json", encoding="utf-8")
    assert confirmed.read_sidecar(folder) == [] and confirmed.read_sidecar(tmp_path / "none") == []


def test_confirmations_survive_database_rebuild(config_file, media, tmp_path):
    from videosearch.config import ensure_folders, load_config
    cfg = load_config(config_file)
    ensure_folders(cfg)
    con = db.connect(cfg.folders.db_path)
    drop(media["red"], cfg.folders.inbox)
    Ingest(cfg, con).run()
    vid = con.execute("SELECT id FROM videos").fetchone()[0]
    clip = con.execute("SELECT id FROM clips WHERE video_id=? ORDER BY idx", (vid,)).fetchone()[0]
    confirmed.confirm(con, cfg.folders.sidecars, vid, "red car turning", clip, qvec("red car turning"))
    con.close()

    fresh = db.connect(tmp_path / "fresh.db")
    drop(media["red"], cfg.folders.inbox)
    Ingest(cfg, fresh).run()
    new_id = fresh.execute("SELECT id FROM videos WHERE duplicate_of IS NULL").fetchone()[0]
    items = confirmed.list_confirmed(fresh, new_id)
    assert [(i["query"], i["clip_idx"]) for i in items] == [("red car turning", 0)]
    assert fresh.execute("SELECT vec FROM confirmed_queries").fetchone()["vec"] is None   # filled by search
    fresh.close()


# ------------------------------------------------------------------ search

def test_exact_confirmed_query_puts_the_video_first_and_skips_the_cutoff(con, tmp_path):
    a, ca, b, cb = library(con)
    s = Searcher(con)
    before = s.search("red car turning")
    assert before[0].video_id == b and a not in [r.video_id for r in before]    # cut off: not similar
    assert before[0].confirmed is False and before[0].confirmed_queries == []
    confirmed.confirm(con, tmp_path, a, "red car turning", ca)                  # no vector yet
    res = s.search("Red  car turning")
    assert [r.video_id for r in res][:2] == [a, b]                              # beats the vector hit
    top = res[0]
    assert top.clip_id == ca and top.ranks["confirmed"] == 1 and top.confirmed is True
    assert top.confirmed_queries == ["red car turning"] and top.similarity is not None
    assert res[1].ranks["confirmed"] is None and res[1].confirmed is False
    assert s.timings["confirmed"] >= 0
    assert s.weights["confirmed"] > s.weights["tag"] > s.weights["vector"]
    # the missing vector was embedded and saved by the search
    assert confirmed.from_blob(con.execute("SELECT vec FROM confirmed_queries").fetchone()[0], embed.DIMS) is not None


def test_similar_query_matches_only_above_threshold(con, tmp_path):
    a, ca, b, cb = library(con)
    confirmed.confirm(con, tmp_path, a, "red car turning", ca, qvec("red car turning"))
    s = Searcher(con)
    res = s.search("turning car red")                      # same words: cosine 1.0
    assert res[0].video_id == a and res[0].ranks["confirmed"] == 1
    assert res[0].confirmed is False                        # similar, not the exact query
    assert res[0].confirmed_queries == ["red car turning"]
    far = s.search("red car turning left")                  # shares 3 of 4 words: cosine ~0.87, below
    assert far[0].video_id == b and all(r.ranks["confirmed"] is None for r in far)
    assert 0.8 < float(qvec("red car turning") @ qvec("red car turning left")) < confirmed.MIN_SIM


def test_exact_ranks_before_similar_and_similar_by_cosine(con, tmp_path):
    a, ca, b, cb = library(con)
    c = add_video(con, "c.mp4")
    cc = add_clip(con, c, 0, vec_text="gamma", transcript="gamma words")
    confirmed.confirm(con, tmp_path, a, "turning car red", ca, qvec("turning car red"))   # similar
    confirmed.confirm(con, tmp_path, c, "car red turning", cc, qvec("car red turning"))   # similar
    confirmed.confirm(con, tmp_path, b, "red car turning", cb, qvec("red car turning"))   # exact
    res = Searcher(con).search("red car turning")
    got = [(r.video_id, r.ranks["confirmed"]) for r in res][:3]
    assert got[0] == (b, 1)                                  # exact first
    assert sorted(r for _, r in got[1:]) == [2, 3] and {v for v, _ in got[1:]} == {a, c}


def test_only_the_confirmed_clip_gets_the_rank(con, tmp_path):
    a = add_video(con, "a.mp4")
    c0 = add_clip(con, a, 0, vec_text="zorblat zorblat", transcript="x")
    c1 = add_clip(con, a, 1, vec_text="other", transcript="y")
    confirmed.confirm(con, tmp_path, a, "zorblat", c1, qvec("zorblat"))
    res = Searcher(con).search("zorblat", all_matches=True)
    assert res[0].clip_id == c1 and res[0].ranks["confirmed"] == 1
    assert [m.ranks["confirmed"] for m in res[0].more_matches] == [None]


def test_stale_clip_id_falls_back_to_clip_index_then_to_the_whole_video(con, tmp_path):
    a = add_video(con, "a.mp4")
    c0 = add_clip(con, a, 0, vec_text="p", transcript="x")
    c1 = add_clip(con, a, 1, vec_text="q", transcript="y")
    confirmed.confirm(con, tmp_path, a, "zorblat", c1, qvec("zorblat"))
    con.execute("UPDATE confirmed_queries SET clip_id=424242")           # the clip id changed
    assert Searcher(con).search("zorblat")[0].clip_id == c1              # found again by its index
    con.execute("UPDATE confirmed_queries SET clip_idx=77")
    res = Searcher(con).search("zorblat")
    assert res[0].video_id == a and res[0].ranks["confirmed"] == 1 and \
        [m.ranks["confirmed"] for m in res[0].more_matches] == [1]


def test_hidden_or_filtered_videos_do_not_match_and_retriever_can_be_off(con, tmp_path):
    a = add_video(con, "a.mp4", speech="de")
    ca = add_clip(con, a, 0, vec_text="p", transcript="x")
    p = add_video(con, "p.mp4", status="pending")
    cp = add_clip(con, p, 0, vec_text="q", transcript="y")
    confirmed.confirm(con, tmp_path, a, "zorblat", ca)
    confirmed.confirm(con, tmp_path, p, "zorblat", cp)
    s = Searcher(con)
    assert [r.file_name for r in s.search("zorblat")] == ["a.mp4"]
    assert [r.file_name for r in s.search("zorblat", lang="de")] == ["a.mp4"]
    assert s.search("zorblat", lang="fr") == []
    s.retrievers = frozenset({"vector"})
    res = s.search("zorblat", all_matches=True)
    assert all(r.ranks["confirmed"] is None for r in res)
    assert res and res[0].confirmed is True                              # the check state stays right


def test_recent_query_vector_is_reused(con, monkeypatch):
    calls = []
    real = FakeEmbedder.embed_query
    monkeypatch.setattr(FakeEmbedder, "embed_query", lambda self, t: calls.append(t) or real(self, t))
    library(con)
    s = Searcher(con)
    s.search("red car turning")
    assert calls == ["red car turning"]
    assert np.allclose(s.query_vector("  red car turning "), qvec("red car turning"))
    assert calls == ["red car turning"]                                   # no second model call


# ------------------------------------------------------------------ API

def test_api_confirm_flow(cfg, lib):
    client, _ = make_client(cfg)
    assert client.get(f"/api/videos/{lib.a}/confirmed").json() == {"video_id": lib.a, "queries": []}
    res = client.get("/api/search", params={"q": "the quick fox"}).json()
    assert res["results"][0]["confirmed"] is False and res["results"][0]["confirmed_queries"] == []

    r = client.post(f"/api/videos/{lib.a}/confirm", json={"query": "zorblat dance", "clip_id": lib.c1})
    assert r.status_code == 200 and r.json()["confirmed"] is True
    assert [(q["query"], q["clip_id"], q["clip_idx"]) for q in r.json()["queries"]] == \
        [("zorblat dance", lib.c1, 1)]
    con = db.connect(cfg.folders.db_path)
    assert len(con.execute("SELECT vec FROM confirmed_queries").fetchone()[0]) == embed.DIMS * 4
    con.close()
    assert (cfg.folders.sidecars / "sha-a.mp4" / "confirmed.json").is_file()

    top = client.get("/api/search", params={"q": "Zorblat  dance"}).json()
    assert top["results"][0]["video_id"] == lib.a and top["results"][0]["clip_id"] == lib.c1
    assert top["results"][0]["confirmed"] is True and top["results"][0]["ranks"]["confirmed"] == 1
    assert top["results"][0]["confirmed_queries"] == ["zorblat dance"] and "confirmed" in top["timings_ms"]
    assert client.get(f"/api/videos/{lib.copy}/confirmed").json()["queries"][0]["query"] == "zorblat dance"

    r = client.request("DELETE", f"/api/videos/{lib.a}/confirm", json={"query": "ZORBLAT dance"})
    assert r.status_code == 200 and r.json() == {"video_id": lib.a, "confirmed": False, "queries": []}
    after = client.get("/api/search", params={"q": "zorblat dance", "all": 1}).json()
    assert all(not x["confirmed"] for x in after["results"])


def test_api_unconfirm_by_query_parameter(cfg, lib):
    client, _ = make_client(cfg)
    client.post(f"/api/videos/{lib.a}/confirm", json={"query": "zorblat"})
    r = client.delete(f"/api/videos/{lib.a}/confirm", params={"query": "zorblat"})
    assert r.status_code == 200 and r.json()["queries"] == []


def test_api_confirm_errors_and_guard(cfg, lib):
    client, _ = make_client(cfg)
    assert client.get("/api/videos/9999/confirmed").status_code == 404
    assert client.post("/api/videos/9999/confirm", json={"query": "x"}).status_code == 404
    assert client.request("DELETE", "/api/videos/9999/confirm", json={"query": "x"}).status_code == 404
    assert client.post(f"/api/videos/{lib.a}/confirm", json={"query": "  "}).status_code == 422
    assert client.post(f"/api/videos/{lib.a}/confirm", json={"query": "x" * 500}).status_code == 422
    assert client.post(f"/api/videos/{lib.a}/confirm", json={"nope": 1}).status_code == 422
    assert client.delete(f"/api/videos/{lib.a}/confirm").status_code == 422
    evil = {"Origin": "http://evil.example"}
    assert client.post(f"/api/videos/{lib.a}/confirm", json={"query": "x"}, headers=evil).status_code == 403
    assert client.request("DELETE", f"/api/videos/{lib.a}/confirm", json={"query": "x"},
                          headers=evil).status_code == 403


def test_api_confirm_without_embedder_stores_empty_vector_filled_by_search(cfg, lib, monkeypatch):
    client, _ = make_client(cfg)
    monkeypatch.setattr(client.app.state.searcher, "query_vector",
                        lambda q: (_ for _ in ()).throw(RuntimeError("no model")))
    assert client.post(f"/api/videos/{lib.a}/confirm", json={"query": "zorblat"}).status_code == 200
    con = db.connect(cfg.folders.db_path)
    assert con.execute("SELECT vec FROM confirmed_queries").fetchone()[0] is None
    con.close()
    top = client.get("/api/search", params={"q": "zorblat"}).json()["results"][0]
    assert top["video_id"] == lib.a and top["confirmed"] is True


# ------------------------------------------------------------------ CLI

def test_cli_confirmed(cfg, lib, config_file, capsys):
    base = ["-c", str(config_file), "confirmed"]
    assert main([*base, "a.mp4"]) == 0
    assert capsys.readouterr().out.strip() == "(no confirmed queries)"
    con = db.connect(cfg.folders.db_path)
    confirmed.confirm(con, cfg.folders.sidecars, lib.a, "zorblat dance", lib.c0)
    confirmed.confirm(con, cfg.folders.sidecars, lib.a, "red car turning")
    con.close()
    assert main([*base, str(lib.a)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert [line.split("\t")[0] for line in out] == ["zorblat dance", "red car turning"]
    assert main([*base, "a.mp4", "--remove", "Zorblat  Dance"]) == 0
    assert [line.split("\t")[0] for line in capsys.readouterr().out.splitlines()] == ["red car turning"]
    assert main([*base, "a.mp4", "--remove", "red car turning"]) == 0
    assert capsys.readouterr().out.strip() == "(no confirmed queries)"
    assert main([*base, "nothere.mp4"]) == 2
    assert "no video" in capsys.readouterr().err
