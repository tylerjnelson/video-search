"""Near-duplicate flagging: pair score, candidate search, storage, API, CLI and the ingest hook."""

import sqlite3
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from videosearch import db, embed, neardup
from videosearch.cli import main
from videosearch.config import Duplicates, ConfigError, ensure_folders, load_config
from videosearch.search import Searcher
from videosearch.service import create_app
from test_embed import drop, env, make_video, needs_ffmpeg  # noqa: F401  (fixtures and helpers)

DIMS = embed.DIMS
RNG = np.random.default_rng(7)


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def rand_clips(n):
    return unit(RNG.normal(size=(n, DIMS)))


def noisy(clips, amount):
    """A near-copy: the same clips with a little noise (cosine to the original is about 1/sqrt(1+amount^2))."""
    return unit(clips + amount * unit(RNG.normal(size=clips.shape)))


@pytest.fixture
def cfg(config_file):
    c = load_config(config_file)
    ensure_folders(c)
    return replace(c, duplicates=Duplicates(near_threshold=0.9, near_min_duration_ratio=0.5))


@pytest.fixture
def con(cfg):
    con = db.connect(cfg.folders.db_path)
    yield con
    con.close()


_n = [0]


def add_video(con, clips, *, duration=10.0, status="done", duplicate_of=None, missing=0,
              embed_at="t1", name=None):
    """A video row with one clip per row of `clips` and those vectors stored."""
    _n[0] += 1
    name = name or f"v{_n[0]}.mp4"
    vid = con.execute(
        "INSERT INTO videos(sha256, path, orig_name, size, mtime, duration, width, height, status, "
        "duplicate_of, missing) VALUES (?, ?, ?, 1000, 0, ?, 640, 360, ?, ?, ?)",
        (f"{_n[0]:064x}", f"/lib/{name}", name, duration, status, duplicate_of, missing)).lastrowid
    cids = []
    for i in range(len(clips)):
        cids.append(con.execute(
            "INSERT INTO clips(video_id, idx, start_s, end_s, thumb_path) VALUES (?, ?, ?, ?, ?)",
            (vid, i, i * 10.0, i * 10.0 + 10, f"thumbs/{i}.jpg")).lastrowid)
    if len(cids):
        embed.store_vectors(con, cids, np.asarray(clips, dtype=np.float32))
    if embed_at is not None:
        con.execute("INSERT INTO video_stages(video_id, stage, version, done_at) VALUES (?, 'embed', 'x', ?)",
                    (vid, embed_at))
    return vid


def pairs(con, status=None):
    sql = "SELECT video_a, video_b, score, status FROM near_duplicates"
    if status:
        sql += f" WHERE status='{status}'"
    return [(r["video_a"], r["video_b"]) for r in con.execute(sql + " ORDER BY id")]


# ------------------------------------------------------------------ the score

def test_pair_score_identical_and_unrelated():
    a = rand_clips(3)
    assert neardup.pair_score(a, a) == pytest.approx(1.0, abs=1e-3)
    assert abs(neardup.pair_score(a, rand_clips(2))) < 0.2


def test_pair_score_is_symmetric_and_uses_the_weaker_direction():
    a = rand_clips(4)
    b = np.concatenate([a[:1], rand_clips(1)])        # shares one of its two clips with a
    assert neardup.pair_score(a, b) == pytest.approx(neardup.pair_score(b, a))
    # a -> b: one clip of four matches (mean about 0.25); b -> a: one of two (about 0.5)
    assert neardup.pair_score(a, b) < 0.4


def test_pair_score_of_a_trimmed_copy_stays_high():
    a = rand_clips(4)
    assert neardup.pair_score(a, noisy(a[:3], 0.2)) < neardup.pair_score(a, noisy(a, 0.2))
    assert neardup.pair_score(a[:3], noisy(a[:3], 0.2)) > 0.95


def test_duration_ratio():
    assert neardup.duration_ratio(5, 10) == 0.5 and neardup.duration_ratio(10, 5) == 0.5
    assert neardup.duration_ratio(None, 5) is None and neardup.duration_ratio(0, 5) is None


# ------------------------------------------------------------------ first pass

def test_candidate_pairs_prefilter_finds_the_close_ones_only():
    base = [rand_clips(2) for _ in range(30)]
    vectors = base + [noisy(base[3], 0.1), noisy(base[17], 0.1)]
    lib = neardup.build_library(list(range(1, 33)), [10.0] * 32, vectors)
    found = neardup.candidate_pairs(lib, list(range(32)), pre_threshold=0.8)
    assert found == {(3, 30), (17, 31)}


def test_candidate_pairs_limits_neighbours_per_video():
    base = rand_clips(1)
    vectors = [noisy(base, 0.05) for _ in range(6)]
    lib = neardup.build_library(list(range(1, 7)), [10.0] * 6, vectors)
    found = neardup.candidate_pairs(lib, [0], pre_threshold=0.5, neighbours=2)
    assert len(found) == 2 and all(0 in p for p in found)


def test_candidate_pairs_chunks_do_not_change_the_result():
    base = [rand_clips(1) for _ in range(12)]
    vectors = base + [noisy(base[i], 0.1) for i in (0, 5, 9)]
    lib = neardup.build_library(list(range(1, 16)), [10.0] * 15, vectors)
    a = neardup.candidate_pairs(lib, list(range(15)), pre_threshold=0.8, chunk=4)
    b = neardup.candidate_pairs(lib, list(range(15)), pre_threshold=0.8, chunk=256)
    assert a == b == {(0, 12), (5, 13), (9, 14)}


def test_candidate_pairs_edge_cases():
    assert neardup.candidate_pairs(neardup.build_library([], [], []), [], pre_threshold=0.5) == set()
    one = neardup.build_library([1], [5.0], [rand_clips(1)])
    assert neardup.candidate_pairs(one, [0], pre_threshold=0.0) == set()


# ------------------------------------------------------------------ running

def test_flags_near_copies_not_unrelated_videos(cfg, con):
    a = rand_clips(3)
    va = add_video(con, a)
    vb = add_video(con, noisy(a, 0.15))              # cosine about 0.99
    add_video(con, rand_clips(3))
    r = neardup.update(cfg, con)
    assert pairs(con) == [(va, vb)] and (r.flagged_new, r.flagged, r.checked, r.videos) == (1, 1, 3, 3)
    row = con.execute("SELECT * FROM near_duplicates").fetchone()
    assert row["video_a"] < row["video_b"] and row["status"] == "flagged" and row["score"] > 0.97


def test_threshold_decides(cfg, con):
    a = rand_clips(2)
    add_video(con, a)
    add_video(con, noisy(a, 0.6))                    # cosine about 0.86
    assert neardup.update(cfg, con).flagged == 0
    strict = replace(cfg, duplicates=Duplicates(near_threshold=0.85, near_min_duration_ratio=0.5))
    assert neardup.update(strict, con, all_videos=True).flagged == 1


def test_duration_guard_exact(cfg, con):
    a = rand_clips(2)
    long_, short = add_video(con, a, duration=100.0), add_video(con, noisy(a, 0.1), duration=20.0)
    assert neardup.update(cfg, con).flagged == 0
    unknown = add_video(con, noisy(a, 0.1), duration=None)   # no duration: the guard is skipped
    neardup.update(cfg, con)
    assert sorted(pairs(con)) == sorted([(long_, unknown), (short, unknown)])


def test_dismissed_pair_stays_dismissed(cfg, con):
    a = rand_clips(2)
    va, vb = add_video(con, a), add_video(con, noisy(a, 0.1))
    neardup.update(cfg, con)
    con.execute("UPDATE near_duplicates SET status='dismissed'")
    r = neardup.update(cfg, con, all_videos=True)
    assert pairs(con, "dismissed") == [(va, vb)] and pairs(con, "flagged") == []
    assert (r.flagged_new, r.flagged, r.dismissed) == (0, 0, 1)


def test_missing_duplicate_and_unsearchable_videos_are_left_out(cfg, con):
    a = rand_clips(2)
    va = add_video(con, a)
    add_video(con, noisy(a, 0.1), missing=1)
    add_video(con, noisy(a, 0.1), status="failed")
    add_video(con, noisy(a, 0.1), duplicate_of=va, status="duplicate")
    assert neardup.update(cfg, con).flagged == 0 and pairs(con) == []


def test_a_pair_is_ignored_while_a_video_is_missing_and_returns_with_it(cfg, con):
    a = rand_clips(2)
    va, vb = add_video(con, a), add_video(con, noisy(a, 0.1))
    neardup.update(cfg, con)
    con.execute("UPDATE videos SET missing=1 WHERE id=?", (vb,))
    assert neardup.counts(con) == (0, 0)
    con.execute("UPDATE videos SET missing=0 WHERE id=?", (vb,))
    assert neardup.counts(con) == (1, 0)
    assert con.execute(f"SELECT COUNT(*) {neardup.VISIBLE_PAIRS}").fetchone()[0] == 1


def test_incremental_run_compares_only_new_videos_against_all(cfg, con, monkeypatch):
    a, b = rand_clips(2), rand_clips(2)
    old = [add_video(con, a), add_video(con, noisy(a, 0.1)), add_video(con, b)]
    neardup.update(cfg, con)
    assert len(pairs(con)) == 1
    assert neardup.update(cfg, con).checked == 0     # nothing new: nothing to do

    queried = []
    real = neardup.candidate_pairs
    monkeypatch.setattr(neardup, "candidate_pairs",
                        lambda lib, queries, **kw: queried.append([lib.ids[i] for i in queries]) or real(lib, queries, **kw))
    new = add_video(con, noisy(b, 0.1))              # a copy of an old video
    r = neardup.update(cfg, con)
    assert queried == [[new]] and (r.checked, r.flagged_new, r.flagged) == (1, 1, 2)
    assert (old[2], new) in pairs(con)


def test_all_checks_every_video_again(cfg, con):
    a = rand_clips(2)
    add_video(con, a), add_video(con, noisy(a, 0.1))
    neardup.update(cfg, con)
    r = neardup.update(cfg, con, all_videos=True)
    assert (r.checked, r.flagged_new, r.flagged) == (2, 0, 1)


def test_all_drops_flags_that_no_longer_hold(cfg, con):
    a = rand_clips(2)
    add_video(con, a), add_video(con, noisy(a, 0.1))
    neardup.update(cfg, con)
    stricter = replace(cfg, duplicates=Duplicates(near_threshold=0.999, near_min_duration_ratio=0.5))
    assert neardup.update(stricter, con, all_videos=True).flagged == 0


def test_a_video_embedded_again_is_checked_again(cfg, con):
    a = rand_clips(2)
    va, vb = add_video(con, a), add_video(con, rand_clips(2))
    neardup.update(cfg, con)
    assert pairs(con) == []
    # vb is re-embedded and now looks like va
    con.execute("DELETE FROM clip_vec WHERE clip_id IN (SELECT id FROM clips WHERE video_id=?)", (vb,))
    cids = [r[0] for r in con.execute("SELECT id FROM clips WHERE video_id=? ORDER BY idx", (vb,))]
    embed.store_vectors(con, cids, noisy(a, 0.1))
    con.execute("UPDATE video_stages SET done_at='t2' WHERE video_id=?", (vb,))
    r = neardup.update(cfg, con)
    assert r.checked == 1 and pairs(con) == [(va, vb)]
    # and when it changes back, the flag goes
    con.execute("DELETE FROM clip_vec WHERE clip_id IN (SELECT id FROM clips WHERE video_id=?)", (vb,))
    embed.store_vectors(con, cids, rand_clips(2))
    con.execute("UPDATE video_stages SET done_at='t3' WHERE video_id=?", (vb,))
    neardup.update(cfg, con)
    assert pairs(con) == []


def test_videos_without_vectors_are_skipped(cfg, con):
    add_video(con, np.zeros((0, DIMS)))
    assert neardup.update(cfg, con).videos == 0


def test_run_records_a_job(cfg, con):
    a = rand_clips(2)
    add_video(con, a), add_video(con, noisy(a, 0.1))
    r = neardup.run(cfg, con)
    job = con.execute("SELECT * FROM jobs WHERE id=?", (r.job_id,)).fetchone()
    assert job["kind"] == "neardup" and job["status"] == "done" and '"flagged_new": 1' in job["counts"]


def test_update_quietly_never_raises(cfg, con, monkeypatch):
    monkeypatch.setattr(neardup, "update", lambda *a, **k: 1 / 0)
    assert neardup.update_quietly(cfg, con) is None


def test_chunked_scale(cfg, con):
    """A few hundred videos with a handful of copies: only the copies are found."""
    base = [rand_clips(1) for _ in range(120)]
    ids = [add_video(con, b) for b in base]
    for i in (4, 50, 99):
        ids.append(add_video(con, noisy(base[i], 0.1)))
    assert neardup.update(cfg, con).flagged == 3


# ------------------------------------------------------------------ config

def test_config_defaults_and_validation(config_file):
    c = load_config(config_file)
    assert 0 < c.duplicates.near_threshold <= 1 and 0 <= c.duplicates.near_min_duration_ratio <= 1
    config_file.write_text(config_file.read_text() + "\n[duplicates]\nnear_threshold = 0.8\n"
                           "near_min_duration_ratio = 0.3\n")
    c = load_config(config_file)
    assert (c.duplicates.near_threshold, c.duplicates.near_min_duration_ratio) == (0.8, 0.3)
    config_file.write_text(config_file.read_text().replace("= 0.8", "= 1.5"))
    with pytest.raises(ConfigError):
        load_config(config_file)


def test_migration_creates_the_tables(con):
    assert db.schema_version(con) == db.SCHEMA_VERSION
    cols = {r["name"] for r in con.execute("PRAGMA table_info(near_duplicates)")}
    assert cols == {"id", "video_a", "video_b", "score", "status", "found_at"}
    va = add_video(con, rand_clips(1))
    vb = add_video(con, rand_clips(1))
    con.execute("INSERT INTO near_duplicates(video_a, video_b, score) VALUES (?, ?, 0.9)", (va, vb))
    with pytest.raises(sqlite3.IntegrityError):
        con.execute("INSERT INTO near_duplicates(video_a, video_b, score) VALUES (?, ?, 0.9)", (va, vb))
    with pytest.raises(sqlite3.IntegrityError):      # a < b
        con.execute("INSERT INTO near_duplicates(video_a, video_b, score) VALUES (?, ?, 0.9)", (vb, va))
    with pytest.raises(sqlite3.IntegrityError):
        con.execute("UPDATE near_duplicates SET status='maybe'")


# ------------------------------------------------------------------ search and API

@pytest.fixture
def flagged(cfg, con):
    a = rand_clips(2)
    va = add_video(con, a, name="alpha.mp4")
    vb = add_video(con, noisy(a, 0.1), name="beta.mp4")
    vc = add_video(con, rand_clips(2), name="gamma.mp4")
    neardup.update(cfg, con)
    return va, vb, vc


def client_for(cfg):
    return TestClient(create_app(cfg, searcher=Searcher(cfg.folders.db_path)),
                      base_url="http://localhost:8700")


def test_search_results_carry_possible_duplicates(cfg, con, flagged):
    va, vb, vc = flagged
    con.execute("UPDATE clips SET caption='a red ball' WHERE video_id IN (?, ?, ?)", (va, vb, vc))
    s = Searcher(con)
    s.refresh()
    near = s._possible_duplicates(con, [va, vb, vc])
    assert [d["video_id"] for d in near[va]] == [vb] and [d["video_id"] for d in near[vb]] == [va]
    assert vc not in near and near[va][0]["score"] > 0.9 and near[va][0]["path"] == "/lib/beta.mp4"
    from videosearch.search import VideoResult
    assert "possible_duplicates" in VideoResult.__dataclass_fields__


def test_api_list_dismiss_and_status(cfg, con, flagged):
    va, vb, vc = flagged
    client = client_for(cfg)
    d = client.get("/api/neardup").json()
    assert len(d["pairs"]) == 1 and d["dismissed"] == 0
    p = d["pairs"][0]
    assert sorted(v["file_name"] for v in p["videos"]) == ["alpha.mp4", "beta.mp4"]
    v = p["videos"][0]
    assert {"video_id", "path", "duration", "width", "height", "thumbnail"} <= set(v)
    assert v["thumbnail"].startswith("/api/thumb/") and (v["width"], v["height"]) == (640, 360)
    assert client.get("/api/status").json()["library"]["possible_duplicates"] == 1

    r = client.post(f"/api/neardup/{p['id']}/dismiss")
    assert r.status_code == 200
    d = client.get("/api/neardup").json()
    assert d["pairs"] == [] and d["dismissed"] == 1
    assert client.get("/api/status").json()["library"]["possible_duplicates"] == 0
    assert client.post("/api/neardup/9999/dismiss").status_code == 404
    neardup.update(cfg, con, all_videos=True)                       # still dismissed afterwards
    assert client.get("/api/neardup").json()["pairs"] == []


def test_api_list_hides_pairs_with_a_missing_video(cfg, con, flagged):
    con.execute("UPDATE videos SET missing=1 WHERE id=?", (flagged[1],))
    assert client_for(cfg).get("/api/neardup").json()["pairs"] == []


def test_api_dismiss_refuses_a_foreign_origin_and_host(cfg, con, flagged):
    client = client_for(cfg)
    pid = client.get("/api/neardup").json()["pairs"][0]["id"]
    bad = client.post(f"/api/neardup/{pid}/dismiss", headers={"Origin": "http://evil.example"})
    assert bad.status_code == 403
    bad = client.post(f"/api/neardup/{pid}/dismiss", headers={"Host": "evil.example"})
    assert bad.status_code == 403
    assert len(client.get("/api/neardup").json()["pairs"]) == 1
    ok = client.post(f"/api/neardup/{pid}/dismiss", headers={"Origin": "http://localhost:8700"})
    assert ok.status_code == 200


def test_api_neardup_job(cfg, con):
    a = rand_clips(2)
    add_video(con, a), add_video(con, noisy(a, 0.1))
    con.close()
    client = client_for(cfg)
    r = client.post("/api/neardup")
    assert r.status_code == 200 and r.json()["job"]["kind"] == "neardup"
    assert client.app.state.jobs.wait(30)
    cur = client.get("/api/jobs/current").json()
    assert cur["job"]["status"] == "done" and cur["job"]["counts"]["flagged_new"] == 1
    assert len(client.get("/api/neardup").json()["pairs"]) == 1
    assert client.post("/api/neardup", json={"all": True}).status_code == 200
    assert client.app.state.jobs.wait(30)
    assert client.post("/api/neardup", json={"path": "/etc"}).status_code == 422


def test_api_neardup_job_is_refused_while_another_job_holds_the_lock(cfg, con):
    from videosearch.joblock import job_lock

    lock = job_lock(cfg.folders.data, "ingest")
    try:
        assert client_for(cfg).post("/api/neardup").status_code == 409
    finally:
        lock.release()


def test_page_has_the_possible_duplicates_ui():
    web = Path(neardup.__file__).parent / "web"
    html, js = (web / "index.html").read_text(), (web / "app.js").read_text()
    assert 'id="near-list"' in html and 'id="btn-neardup"' in html
    assert "/api/neardup" in js and "Possible duplicate" in js and "Not a duplicate" in js
    assert ".innerHTML" not in js.replace("never innerHTML", "")


# ------------------------------------------------------------------ CLI

def test_cli_neardup_and_status(cfg, con, config_file, capsys):
    a = rand_clips(2)
    add_video(con, a, name="alpha.mp4"), add_video(con, noisy(a, 0.1), name="beta.mp4")
    con.close()
    assert main(["-c", str(config_file), "neardup", "-v"]) == 0
    out = capsys.readouterr().out
    assert "1 newly flagged" in out and "alpha.mp4" in out and "beta.mp4" in out
    assert main(["-c", str(config_file), "neardup"]) == 0
    assert "compared 0 of 2" in capsys.readouterr().out
    assert main(["-c", str(config_file), "neardup", "--all"]) == 0
    assert "compared 2 of 2" in capsys.readouterr().out
    assert main(["-c", str(config_file), "status"]) == 0
    assert "possible duplicates: 1 pair" in capsys.readouterr().out


def test_cli_neardup_is_refused_while_a_job_runs(cfg, con, config_file, capsys):
    from videosearch.joblock import job_lock

    lock = job_lock(cfg.folders.data, "ingest")
    try:
        assert main(["-c", str(config_file), "neardup"]) == 3
    finally:
        lock.release()


# ------------------------------------------------------------------ the ingest hook

@needs_ffmpeg
def test_ingest_flags_new_videos_that_look_like_indexed_ones(env, tmp_path, fake_captioner, capsys,
                                                             config_file):
    """The fake embedder gives every video the same vectors, so any two files count as near-copies."""
    from videosearch.ingest import Ingest

    cfg, con = env
    drop(make_video(tmp_path / "a.mp4", seconds=2.0), cfg.folders.inbox)
    first = Ingest(cfg, con).run()
    assert first.done == 1 and first.possible_duplicates == 0 and neardup.counts(con) == (0, 0)

    drop(make_video(tmp_path / "b.mp4", seconds=2.5), cfg.folders.inbox)
    second = Ingest(cfg, con).run()
    assert second.done == 1 and second.possible_duplicates == 1
    assert neardup.counts(con) == (1, 0)
    assert con.execute("SELECT COUNT(*) FROM near_dup_checked").fetchone()[0] == 2
    assert "possible_duplicates" in second.counts()


@needs_ffmpeg
def test_upgrade_and_embed_backfill_check_what_they_embedded(env, tmp_path, fake_captioner):
    from videosearch.ingest import Ingest

    cfg, con = env
    drop(make_video(tmp_path / "a.mp4", seconds=2.0), cfg.folders.inbox)
    drop(make_video(tmp_path / "b.mp4", seconds=2.5), cfg.folders.inbox)
    assert Ingest(cfg, con).run().possible_duplicates == 1
    con.execute("DELETE FROM near_duplicates")
    con.execute("DELETE FROM near_dup_checked")
    con.execute("DELETE FROM video_stages WHERE stage='embed'")           # out of date: embed again
    r = Ingest(cfg, con).upgrade()
    assert r.stages.get("embed") == 2 and r.possible_duplicates == 1

    con.execute("DELETE FROM near_duplicates")
    con.execute("DELETE FROM near_dup_checked")
    con.execute("DELETE FROM video_stages WHERE stage='embed'")
    assert Ingest(cfg, con).backfill("embed").possible_duplicates == 1


@needs_ffmpeg
def test_ingest_without_new_videos_does_not_run_the_check(env, monkeypatch):
    from videosearch.ingest import Ingest

    cfg, con = env
    called = []
    monkeypatch.setattr(neardup, "update_quietly", lambda *a: called.append(1))
    ing = Ingest(cfg, con)
    assert ing.run().done == 0 and ing.upgrade().done == 0 and ing.backfill("embed").done == 0
    assert called == []


def test_hook_failure_never_fails_the_run(cfg, con, monkeypatch):
    from videosearch.ingest import Ingest

    monkeypatch.setattr(neardup, "update", lambda *a, **k: 1 / 0)
    assert Ingest(cfg, con)._near_duplicates() == 0
