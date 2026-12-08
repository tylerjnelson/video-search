"""Manage tab: exact duplicate cards, the Deleted list and Forget (index entries and sidecars only)."""

import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from test_ingest import drop, media  # noqa: F401  (fixtures)
from test_rescan import OLD, index, put
from test_service import WEB, make_client
from videosearch import db, manage
from videosearch.cli import main
from videosearch.config import ensure_folders, load_config
from videosearch.ingest import Ingest
from videosearch.joblock import JobLock
from videosearch.rescan import rescan
from videosearch.winopen import display_path


@pytest.fixture
def cfg(config_file):
    c = load_config(config_file)
    ensure_folders(c)
    return c


@pytest.fixture
def con(cfg):
    con = db.connect(cfg.folders.db_path)
    yield con
    con.close()


def sidecar(cfg, con, vid):
    """Give the video's sha256 a sidecar folder with a thumbnail and a vector file."""
    sha = con.execute("SELECT sha256 FROM videos WHERE id=?", (vid,)).fetchone()[0]
    d = cfg.folders.sidecars / sha
    (d / "thumbs").mkdir(parents=True, exist_ok=True)
    (d / "thumbs" / "0.jpg").write_bytes(b"\xff\xd8jpeg")
    (d / "embed.npy").write_bytes(b"npy")
    return d


def lose(con, *vids):
    """The files are gone and a rescan flagged the records."""
    for vid in vids:
        p = Path(con.execute("SELECT path FROM videos WHERE id=?", (vid,)).fetchone()[0])
        p.unlink()
        con.execute("UPDATE videos SET missing=1 WHERE id=?", (vid,))


@pytest.fixture
def world(cfg, con):
    """a: lost original with sidecars and near-duplicate rows; b: present original;
    c: lost original with a lost copy c2; d: present original with a lost copy d2;
    e: lost original whose copy e2 is still there."""
    folder = cfg.folders.library
    w = {}
    for n in ("a", "b", "c", "d", "e"):
        w[n] = index(con, put(folder, f"{n}.mp4", (n * 50).encode()), words=f"words of {n}")
        w[n + "_dir"] = sidecar(cfg, con, w[n])
    for n in ("c", "d", "e"):
        w[n + "2"] = index(con, put(folder, f"{n}2.mp4", (n * 50).encode()), status="duplicate",
                           duplicate_of=w[n])
    con.execute("INSERT INTO near_duplicates(video_a, video_b, score) VALUES (?, ?, 0.95)",
                (w["a"], w["b"]))
    con.execute("INSERT INTO near_dup_checked(video_id, embed_at) VALUES (?, 'x')", (w["a"],))
    con.execute("INSERT INTO video_stages(video_id, stage, version) VALUES (?, 'embed', '1')",
                (w["a"],))
    lose(con, w["a"], w["c"], w["c2"], w["d2"], w["e"])
    return w


def count(con, sql, *args):
    return con.execute(sql, args).fetchone()[0]


# ------------------------------------------------------------------ API reads

def test_duplicates_payload_has_card_fields(cfg, con, world):
    con.execute("UPDATE videos SET duration=12.5, width=640, height=360 WHERE id=?", (world["d"],))
    client, _ = make_client(cfg)
    groups = {g["original"]["video_id"]: g for g in client.get("/api/duplicates").json()["groups"]}
    g = groups[world["d"]]
    o, c = g["original"], g["copies"][0]
    assert (o["file_name"], o["missing"], o["duration"], o["width"], o["height"]) == \
        ("d.mp4", False, 12.5, 640, 360)
    assert o["size"] == 50 and o["video_url"].startswith(f"/api/video/{world['d']}?v=") and o["path"].endswith("d.mp4")
    assert o["thumbnail"].startswith("/api/thumb/")
    assert o["windows_path"] == display_path(o["path"]) and c["windows_path"] == display_path(c["path"])
    assert (c["video_id"], c["file_name"], c["missing"]) == (world["d2"], "d2.mp4", True)
    assert (c["duration"], c["width"], c["height"]) == (12.5, 640, 360)   # the original's probe data
    assert c["thumbnail"] == o["thumbnail"]            # a copy shows its original's thumbnail
    assert client.get(c["thumbnail"]).status_code == 200
    assert groups[world["c"]]["original"]["missing"] is True


def test_missing_list(cfg, con, world):
    client, _ = make_client(cfg)
    d = client.get("/api/missing").json()
    kinds = {v["video_id"]: v["kind"] for v in d["videos"]}
    assert d["count"] == 5
    assert set(kinds) == {world["a"], world["c"], world["c2"], world["d2"], world["e"]}
    assert kinds[world["a"]] == "original" and kinds[world["c2"]] == "duplicate"
    a = next(v for v in d["videos"] if v["video_id"] == world["a"])
    assert a["file_name"] == "a.mp4" and a["path"].endswith("a.mp4") and a["ingested_at"]
    assert a["thumbnail"] and client.get(a["thumbnail"]).status_code == 200


# ------------------------------------------------------------------ forget

def test_forget_removes_index_entry_and_sidecars(cfg, con, world):
    clip = count(con, "SELECT id FROM clips WHERE video_id=?", world["a"])
    assert count(con, "SELECT COUNT(*) FROM clip_vec WHERE clip_id=?", clip) == 1
    other = world["b_dir"]
    client, _ = make_client(cfg)
    refreshed = []
    client.app.state.searcher.refresh = lambda: refreshed.append(1)
    r = client.post(f"/api/missing/{world['a']}/forget")
    assert r.status_code == 200 and r.json()["forgotten"] == 1 and r.json()["sidecars_removed"] == 1
    assert refreshed
    assert count(con, "SELECT COUNT(*) FROM videos WHERE id=?", world["a"]) == 0
    assert count(con, "SELECT COUNT(*) FROM clips WHERE video_id=?", world["a"]) == 0
    assert count(con, "SELECT COUNT(*) FROM clips_fts WHERE rowid=?", clip) == 0
    assert count(con, "SELECT COUNT(*) FROM clips_fts_tri WHERE rowid=?", clip) == 0
    assert count(con, "SELECT COUNT(*) FROM clip_vec WHERE clip_id=?", clip) == 0
    assert count(con, "SELECT COUNT(*) FROM video_stages") == 0
    assert count(con, "SELECT COUNT(*) FROM near_duplicates") == 0
    assert count(con, "SELECT COUNT(*) FROM near_dup_checked") == 0
    assert not world["a_dir"].exists() and other.is_dir()       # only its own folder
    assert (cfg.folders.library / "b.mp4").is_file()
    assert client.get("/api/missing").json()["count"] == 4


def test_forget_a_missing_copy_keeps_the_shared_sidecars(cfg, con, world):
    client, _ = make_client(cfg)
    r = client.post(f"/api/missing/{world['d2']}/forget")
    assert r.status_code == 200 and r.json()["sidecars_removed"] == 0
    assert world["d_dir"].is_dir() and (world["d_dir"] / "thumbs" / "0.jpg").is_file()
    assert count(con, "SELECT COUNT(*) FROM videos WHERE id=?", world["d"]) == 1
    assert count(con, "SELECT COUNT(*) FROM clips WHERE video_id=?", world["d"]) == 1


def test_forget_an_original_takes_its_missing_copies(cfg, con, world):
    client, _ = make_client(cfg)
    r = client.post(f"/api/missing/{world['c']}/forget")
    assert r.status_code == 200 and r.json()["forgotten"] == 2
    assert count(con, "SELECT COUNT(*) FROM videos WHERE id IN (?, ?)", world["c"], world["c2"]) == 0
    assert not world["c_dir"].exists()


def test_forget_refuses_a_present_video_and_unknown_ids(cfg, con, world):
    client, _ = make_client(cfg)
    r = client.post(f"/api/missing/{world['b']}/forget")
    assert r.status_code == 409 and "missing" in r.json()["detail"]
    assert client.post("/api/missing/99999/forget").status_code == 404
    assert count(con, "SELECT COUNT(*) FROM videos WHERE id=?", world["b"]) == 1
    assert world["b_dir"].is_dir()


def test_forget_refuses_an_original_with_a_present_copy(cfg, con, world):
    client, _ = make_client(cfg)
    r = client.post(f"/api/missing/{world['e']}/forget")
    assert r.status_code == 409
    assert r.json()["detail"] == "a copy of this video is still in the library; run Rescan first"
    assert count(con, "SELECT COUNT(*) FROM videos WHERE id IN (?, ?)", world["e"], world["e2"]) == 2
    assert world["e_dir"].is_dir()


def test_forget_is_refused_while_a_job_holds_the_lock(cfg, con, world):
    client, _ = make_client(cfg)
    other = JobLock(cfg.folders.data)
    other.acquire("ingest")
    try:
        assert client.post(f"/api/missing/{world['a']}/forget").status_code == 409
        assert client.post("/api/missing/forget_all").status_code == 409
    finally:
        other.release()
    assert count(con, "SELECT COUNT(*) FROM videos WHERE id=?", world["a"]) == 1
    assert world["a_dir"].is_dir()
    assert client.post(f"/api/missing/{world['a']}/forget").status_code == 200
    # the lock is free again afterwards
    assert not JobLock(cfg.folders.data).held_elsewhere()


def test_forget_posts_go_through_the_origin_and_host_guard(cfg, con, world):
    client, _ = make_client(cfg)
    for url in (f"/api/missing/{world['a']}/forget", "/api/missing/forget_all"):
        assert client.post(url, headers={"Origin": "http://evil.example"}).status_code == 403
        assert client.post(url, headers={"Host": "evil.example"}).status_code == 403
    assert count(con, "SELECT COUNT(*) FROM videos WHERE missing=1") == 5
    assert world["a_dir"].is_dir()


def test_forget_all_keeps_originals_with_a_present_copy(cfg, con, world):
    client, _ = make_client(cfg)
    r = client.post("/api/missing/forget_all")
    assert r.status_code == 200
    assert r.json()["forgotten"] == 4 and r.json()["skipped"] == 1
    left = {row[0] for row in con.execute("SELECT id FROM videos")}
    assert left == {world[n] for n in ("b", "d", "e", "e2")}
    assert not world["a_dir"].exists() and not world["c_dir"].exists()
    assert world["d_dir"].is_dir() and world["e_dir"].is_dir()
    assert client.get("/api/missing").json()["count"] == 1


REAL, LINK = "a" * 64, "b" * 64   # sidecar folders are named by sha256


def test_sidecar_delete_stays_inside_the_sidecars_folder(cfg):
    root = cfg.folders.sidecars
    outside = root.parent / "keep"
    outside.mkdir()
    (outside / "f").write_text("x")
    assert manage._remove_sidecars(cfg, "../keep") is False
    assert manage._remove_sidecars(cfg, "..") is False
    assert manage._remove_sidecars(cfg, "") is False
    (root / REAL).mkdir(parents=True)
    (root / LINK).symlink_to(outside, target_is_directory=True)
    assert manage._remove_sidecars(cfg, LINK) is False
    assert (outside / "f").is_file() and root.is_dir()
    assert manage._remove_sidecars(cfg, REAL) is True and not (root / REAL).exists()


def test_forget_then_the_same_file_ingests_as_a_new_video(cfg, con, media, tmp_path):
    drop(media["red"], cfg.folders.inbox)
    assert Ingest(cfg, con).run().done == 1
    v = con.execute("SELECT * FROM videos").fetchone()
    shutil.move(v["path"], tmp_path / "red.mp4")
    assert rescan(cfg, con).missing == 1
    client, _ = make_client(cfg)
    assert client.post(f"/api/missing/{v['id']}/forget").status_code == 200
    assert count(con, "SELECT COUNT(*) FROM videos") == 0
    assert not (cfg.folders.sidecars / v["sha256"]).exists()

    drop(media["red"], cfg.folders.inbox)
    r = Ingest(cfg, con).run()
    assert (r.new, r.done, r.restored, r.duplicates) == (1, 1, 0, 0)
    n = con.execute("SELECT * FROM videos").fetchone()
    assert not n["missing"] and n["status"] == "done"
    assert Path(n["path"]).is_file() and (cfg.folders.sidecars / n["sha256"]).is_dir()
    assert count(con, "SELECT COUNT(*) FROM clips") >= 1


# ------------------------------------------------------------------ CLI

def test_cli_forget_missing(config_file, cfg, con, world, capsys, monkeypatch):
    con.close()
    monkeypatch.setattr("builtins.input", lambda *_: "n")
    assert main(["-c", str(config_file), "forget-missing"]) == 0
    out = capsys.readouterr().out
    assert "5 video(s)" in out and "nothing forgotten" in out
    c2 = db.connect(cfg.folders.db_path)
    assert count(c2, "SELECT COUNT(*) FROM videos") == 8
    c2.close()

    assert main(["-c", str(config_file), "forget-missing", "--yes"]) == 0
    out = capsys.readouterr().out
    assert "forgot 4 video(s)" in out and "1 kept" in out
    c2 = db.connect(cfg.folders.db_path)
    assert count(c2, "SELECT COUNT(*) FROM videos WHERE missing=1") == 1
    c2.close()
    assert not world["a_dir"].exists() and world["b_dir"].is_dir()
    assert main(["-c", str(config_file), "forget-missing", "--yes"]) == 0     # only e is left, kept


def test_cli_forget_missing_refuses_while_another_job_runs(config_file, cfg, world):
    lock = JobLock(cfg.folders.data)
    lock.acquire("ingest")
    try:
        assert main(["-c", str(config_file), "forget-missing", "--yes"]) == 3
    finally:
        lock.release()
    assert world["a_dir"].is_dir()


# ------------------------------------------------------------------ page

def test_page_has_a_manage_tab_with_three_sections_and_uses_textcontent():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    js = (WEB / "app.js").read_text(encoding="utf-8")
    assert 'data-tab="manage"' in html and ">Manage<" in html and "<h2>Manage</h2>" in html
    assert ">Duplicates<" not in html and 'data-tab="duplicates"' not in html
    order = [html.index(t) for t in ("Possible duplicates</h3>", "Exact duplicates</h3>", "Deleted</h3>")]
    assert order == sorted(order)
    assert '"duplicates"' in js and 'return "manage"' in js          # #duplicates still opens Manage
    assert "/api/missing" in js and "/forget" in js and "forget_all" in js and "window.confirm" in js
    assert "function renderFileCard" in js and js.count("renderFileCard(") >= 4
    assert "makePreview(v, 0)" in js
    assert "innerHTML" not in js.replace("never innerHTML", "")
    assert "textContent" in js
