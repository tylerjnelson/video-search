"""Rescan: follow moved or renamed library files by hash, flag lost ones, record new copies."""

import os
import shutil
import sqlite3
import time
from dataclasses import replace
from pathlib import Path

import pytest
import sqlite_vec
from fastapi.testclient import TestClient

from videosearch import db, rescan as rescan_mod
from videosearch.cli import main
from videosearch.config import ensure_folders, load_config
from videosearch.fsutil import sha256_file
from videosearch.ingest import Ingest
from videosearch.rescan import rescan
from videosearch.search import Searcher
from videosearch.service import create_app
from videosearch.winopen import display_path
from test_ingest import drop, media  # noqa: F401  (fixtures)
from test_search import add_clip

OLD = time.time() - 3600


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


def put(folder: Path, name: str, data: bytes, mtime: float = OLD) -> Path:
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    os.utime(path, (mtime, mtime))
    return path


def index(con, path: Path, *, status="done", duplicate_of=None, words=None) -> int:
    """An indexed video for a file that exists, with one clip so that search can find it."""
    st = path.stat()
    vid = con.execute(
        "INSERT INTO videos(sha256, path, orig_name, size, mtime, status, duplicate_of, speech_lang) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, 'en')",
        (sha256_file(path), str(path), path.name, st.st_size, st.st_mtime, status, duplicate_of)).lastrowid
    if status == "done" and duplicate_of is None:
        add_clip(con, vid, 0, transcript=words or f"words of {path.stem}")
    return vid


def row(con, vid):
    return con.execute("SELECT * FROM videos WHERE id=?", (vid,)).fetchone()


@pytest.fixture
def lib(cfg, con):
    """Three indexed videos of different content in the library folder."""
    folder = cfg.folders.library
    files = {n: put(folder, f"{n}.mp4", (n * 100).encode()) for n in ("alpha", "bravo", "charlie")}
    ids = {n: index(con, p, words=f"{n} zebra" if n == "alpha" else None) for n, p in files.items()}
    return folder, files, ids


@pytest.fixture
def hashing(monkeypatch):
    """Paths hashed during a rescan."""
    calls = []

    def counting(path):
        calls.append(Path(path))
        return sha256_file(path)

    monkeypatch.setattr(rescan_mod, "sha256_file", counting)
    return calls


def test_unchanged_files_are_not_read(cfg, con, lib, hashing):
    r = rescan(cfg, con)
    assert (r.checked, r.unchanged, r.hashed, r.rematched, r.missing) == (3, 3, 0, 0, 0)
    assert hashing == [] and r.unindexed == 0
    job = con.execute("SELECT kind, status, counts FROM jobs").fetchone()
    assert (job["kind"], job["status"]) == ("rescan", "done") and '"unchanged": 3' in job["counts"]


def test_rename_in_place(cfg, con, lib, hashing):
    folder, files, ids = lib
    files["bravo"].rename(folder / "renamed.mp4")
    r = rescan(cfg, con)
    assert (r.rematched, r.missing, r.unchanged) == (1, 0, 2)
    assert r.hashed == 1 and hashing == [folder / "renamed.mp4"]       # only the same-size candidate
    v = row(con, ids["bravo"])
    assert v["path"] == str(folder / "renamed.mp4") and v["orig_name"] == "renamed.mp4"
    assert v["status"] == "done" and not v["missing"]
    assert r.moved == [(str(files["bravo"]), str(folder / "renamed.mp4"))]
    assert rescan(cfg, con).unchanged == 3                             # settled


def test_renamed_file_is_found_by_its_new_name_in_search(cfg, con, lib):
    folder, files, ids = lib
    files["bravo"].rename(folder / "sunset_beach.mp4")
    rescan(cfg, con)
    hits = Searcher(con).search('"sunset"')
    assert hits and hits[0].video_id == ids["bravo"]


def test_move_into_a_subfolder(cfg, con, lib):
    folder, files, ids = lib
    (folder / "sub" / "deeper").mkdir(parents=True)
    files["charlie"].rename(folder / "sub" / "deeper" / "charlie.mp4")
    r = rescan(cfg, con)
    assert r.rematched == 1 and r.missing == 0 and r.unindexed == 0
    assert row(con, ids["charlie"])["path"] == str(folder / "sub" / "deeper" / "charlie.mp4")


def test_content_is_checked_when_the_size_matches_but_not_the_time(cfg, con, lib, hashing):
    folder, files, ids = lib
    moved = folder / "x.mp4"
    files["alpha"].rename(moved)
    os.utime(moved, (OLD + 500, OLD + 500))        # copied, time not kept
    r = rescan(cfg, con)
    assert r.rematched == 1 and row(con, ids["alpha"])["path"] == str(moved)
    assert abs(row(con, ids["alpha"])["mtime"] - (OLD + 500)) < 1


def test_only_same_size_files_are_hashed(cfg, con, lib, hashing):
    folder, files, ids = lib
    files["alpha"].unlink()
    put(folder, "other.mp4", b"z" * 7)             # a size no record has
    r = rescan(cfg, con)
    assert hashing == [] and r.missing == 1 and r.unindexed == 1


def test_deleted_file_is_missing_hidden_from_search_and_restored(cfg, con, lib, tmp_path):
    folder, files, ids = lib
    assert Searcher(con).search("zebra")[0].video_id == ids["alpha"]
    removed = tmp_path / "removed"
    removed.mkdir()
    shutil.move(files["alpha"], removed / "alpha.mp4")

    r = rescan(cfg, con)
    assert (r.missing, r.unchanged) == (1, 2) and r.missing_paths == [str(files["alpha"])]
    v = row(con, ids["alpha"])
    assert v["missing"] == 1 and v["status"] == "done"
    assert Searcher(con).search("zebra") == []
    assert con.execute("SELECT COUNT(*) FROM clips WHERE video_id=?", (ids["alpha"],)).fetchone()[0] == 1
    assert rescan(cfg, con).missing == 1                      # still missing, still reported

    shutil.move(removed / "alpha.mp4", files["alpha"])
    r = rescan(cfg, con)
    assert (r.restored, r.missing, r.rematched, r.unchanged) == (1, 0, 0, 2)
    v = row(con, ids["alpha"])
    assert v["missing"] == 0 and v["status"] == "done" and v["path"] == str(files["alpha"])
    assert Searcher(con).search("zebra")[0].video_id == ids["alpha"]


def test_missing_file_restored_under_another_name(cfg, con, lib, tmp_path):
    folder, files, ids = lib
    shutil.move(files["alpha"], tmp_path / "alpha.mp4")
    rescan(cfg, con)
    shutil.move(tmp_path / "alpha.mp4", folder / "elsewhere" / "a2.mp4") if (folder / "elsewhere").mkdir() is None else None
    r = rescan(cfg, con)
    assert r.restored == 1 and r.rematched == 0
    v = row(con, ids["alpha"])
    assert not v["missing"] and v["path"] == str(folder / "elsewhere" / "a2.mp4")


def test_swapped_names_are_matched_by_content(cfg, con, lib):
    folder, files, ids = lib
    a, b = files["alpha"], files["charlie"]
    a_data, b_data = a.read_bytes(), b.read_bytes()
    a.write_bytes(b_data)                          # same names, contents exchanged (times kept)
    b.write_bytes(a_data)
    for p in (a, b):
        os.utime(p, (OLD, OLD))
    r = rescan(cfg, con)
    assert (r.rematched, r.missing, r.unchanged, r.unindexed) == (2, 0, 1, 0)
    assert row(con, ids["alpha"])["path"] == str(b) and row(con, ids["charlie"])["path"] == str(a)
    assert row(con, ids["alpha"])["orig_name"] == "charlie.mp4"
    assert rescan(cfg, con).unchanged == 3


def test_new_copy_of_an_indexed_file_is_recorded_as_a_duplicate(cfg, con, lib):
    folder, files, ids = lib
    copy = put(folder, "copies/alpha copy.mp4", files["alpha"].read_bytes(), OLD - 50)
    r = rescan(cfg, con)
    assert (r.new_duplicates, r.unindexed) == (1, 0) and r.duplicate_paths == [str(copy)]
    d = con.execute("SELECT * FROM videos WHERE path=?", (str(copy),)).fetchone()
    assert d["status"] == "duplicate" and d["duplicate_of"] == ids["alpha"] and d["orig_name"] == "alpha copy.mp4"
    assert files["alpha"].exists() and copy.exists()           # nothing moved
    r = rescan(cfg, con)
    assert (r.new_duplicates, r.unchanged) == (0, 4)


def test_copy_of_a_missing_original_is_not_a_duplicate(cfg, con, lib, tmp_path):
    folder, files, ids = lib
    shutil.move(files["alpha"], tmp_path / "gone.mp4")
    copy = put(folder, "alpha again.mp4", (tmp_path / "gone.mp4").read_bytes())
    r = rescan(cfg, con)                                       # the "copy" is the file coming back
    assert (r.rematched, r.new_duplicates, r.unindexed, r.missing) == (1, 0, 0, 0)
    assert row(con, ids["alpha"])["path"] == str(copy)


def test_copy_takes_over_when_the_original_file_is_gone(cfg, con, lib, tmp_path):
    folder, files, ids = lib
    c1 = put(folder, "c1.mp4", files["alpha"].read_bytes())
    c2 = put(folder, "c2.mp4", files["alpha"].read_bytes())
    d1 = index(con, c1, status="duplicate", duplicate_of=ids["alpha"])
    d2 = index(con, c2, status="duplicate", duplicate_of=ids["alpha"])
    shutil.move(files["alpha"], tmp_path / "alpha.mp4")
    r = rescan(cfg, con)
    assert (r.rematched, r.missing, r.unchanged) == (1, 0, 3) and r.moved == [(str(files["alpha"]), str(c1))]
    v = row(con, ids["alpha"])
    assert v["path"] == str(c1) and v["orig_name"] == "c1.mp4" and not v["missing"]
    assert row(con, d1) is None and row(con, d2)["duplicate_of"] == ids["alpha"]
    assert c1.exists() and c2.exists()
    assert Searcher(con).search("zebra")[0].video_id == ids["alpha"]
    assert rescan(cfg, con).unchanged == 4


def test_missing_original_with_a_copy_found_in_the_same_rescan(cfg, con, lib, tmp_path):
    folder, files, ids = lib
    shutil.move(files["alpha"], tmp_path / "alpha.mp4")
    new = put(folder, "found.mp4", (tmp_path / "alpha.mp4").read_bytes())
    r = rescan(cfg, con)
    assert (r.rematched, r.new_duplicates, r.missing) == (1, 0, 0)
    assert row(con, ids["alpha"])["path"] == str(new)


def test_unknown_new_file_is_reported_not_ingested(cfg, con, lib):
    folder, files, ids = lib
    new = put(folder, "mystery.mkv", b"never seen")
    put(folder, "notes.txt", b"not a video")
    put(folder, ".hidden.mp4", b"hidden")
    put(folder, "_failed/broken.mp4", b"in the failed folder")
    r = rescan(cfg, con)
    assert r.unindexed == 1 and r.unindexed_paths == [str(new)]
    assert con.execute("SELECT COUNT(*) FROM videos").fetchone()[0] == 3
    assert r.report()["unindexed"] == [str(new)]


def test_recent_files_are_skipped(cfg, con, lib):
    folder, files, ids = lib
    cfg = replace(cfg, ingest=replace(cfg.ingest, stable_seconds=120))
    fresh = put(folder, "copying.mp4", b"half a file", time.time() - 5)
    files["bravo"].rename(folder / "b2.mp4")
    os.utime(folder / "b2.mp4", (time.time() - 3, time.time() - 3))    # moved file still being written
    r = rescan(cfg, con)
    assert r.skipped_recent == 2 and r.unindexed == 0 and r.rematched == 0
    assert r.missing == 1 and fresh.exists()                  # nothing taken from a half-written file


def test_failed_and_pending_records_are_left_alone(cfg, con, lib):
    con.execute("INSERT INTO videos(sha256, path, orig_name, size, mtime, status) "
                "VALUES ('f', '/nowhere/failed.mp4', 'failed.mp4', 1, 0, 'failed')")
    r = rescan(cfg, con)
    assert r.checked == 3 and r.missing == 0


def test_files_are_never_changed(cfg, con, lib, tmp_path):
    folder, files, ids = lib
    before = {p: p.read_bytes() for p in files.values()}
    files["bravo"].rename(folder / "b.mp4")
    put(folder, "dup.mp4", before[files["alpha"]])
    rescan(cfg, con)
    assert sorted(p.name for p in folder.rglob("*") if p.is_file()) == [
        "alpha.mp4", "b.mp4", "charlie.mp4", "dup.mp4"]


# ------------------------------------------------------------------ migration, CLI

def test_migration_adds_the_missing_flag(tmp_path):
    path = tmp_path / "old.db"
    con = sqlite3.connect(path, isolation_level=None)
    con.enable_load_extension(True)
    sqlite_vec.load(con)
    for version in range(3):
        con.executescript(f"BEGIN;\n{db.MIGRATIONS[version]}\nPRAGMA user_version = {version + 1};\nCOMMIT;")
    con.execute("INSERT INTO videos(sha256, path, orig_name, size, mtime) VALUES ('s', 'p', 'n', 1, 0)")
    con.close()
    con = db.connect(path)
    assert db.schema_version(con) == db.SCHEMA_VERSION
    assert con.execute("SELECT missing FROM videos").fetchone()[0] == 0


def test_cli_rescan_and_status(config_file, cfg, con, lib, capsys):
    folder, files, ids = lib
    files["bravo"].rename(folder / "b.mp4")
    files["alpha"].rename(folder.parent / "away.mp4")
    put(folder, "new.mp4", b"unknown")
    con.close()
    assert main(["-c", str(config_file), "rescan", "-v"]) == 0
    out = capsys.readouterr().out
    assert "checked 3 indexed video(s): unchanged 1, moved or renamed 1, missing 1, restored 0" in out
    assert "unindexed 1" in out and "moved: " in out and "-> " in out and "missing: " in out
    assert f"unindexed: {folder / 'new.mp4'}" in out
    assert main(["-c", str(config_file), "status"]) == 0
    out = capsys.readouterr().out
    assert "missing from the library: 1 video(s)" in out and "videos: 2 total" in out


def test_cli_rescan_refuses_while_another_job_runs(config_file, cfg):
    from videosearch.joblock import job_lock

    lock = job_lock(cfg.folders.data, "ingest")
    try:
        assert main(["-c", str(config_file), "rescan"]) == 3
    finally:
        lock.release()


# ------------------------------------------------------------------ service

def test_api_rescan_job_status_and_duplicates(cfg, con, lib, tmp_path):
    folder, files, ids = lib
    dup = put(folder, "alpha2.mp4", files["alpha"].read_bytes())
    index(con, dup, status="duplicate", duplicate_of=ids["alpha"])
    files["bravo"].rename(folder / "b.mp4")
    shutil.move(files["charlie"], tmp_path / "charlie.mp4")
    shutil.move(dup, tmp_path / "alpha2.mp4")
    con.close()

    searcher = Searcher(cfg.folders.db_path, sidecars=cfg.folders.sidecars)
    client = TestClient(create_app(cfg, searcher=searcher), base_url="http://localhost:8700")
    r = client.post("/api/rescan")
    assert r.status_code == 200 and r.json()["job"]["kind"] == "rescan"
    assert client.app.state.jobs.wait(30)

    cur = client.get("/api/jobs/current").json()
    job = cur["job"]
    assert not cur["running"] and job["status"] == "done" and job["error"] is None
    assert (job["counts"]["rematched"], job["counts"]["missing"], job["counts"]["unchanged"]) == (1, 2, 1)
    assert job["report"]["moved"] == [{"from": display_path(str(files["bravo"])),
                                       "to": display_path(str(folder / "b.mp4"))}]   # Windows paths for the page
    assert sorted(job["report"]["missing"]) == sorted(display_path(str(p)) for p in (files["charlie"], dup))
    assert client.get("/api/jobs").json()["jobs"][0]["kind"] == "rescan"

    lib_status = client.get("/api/status").json()["library"]
    assert (lib_status["missing"], lib_status["videos"], lib_status["duplicates"]) == (2, 2, 0)
    groups = client.get("/api/duplicates").json()["groups"]
    assert len(groups) == 1 and groups[0]["original"]["missing"] is False
    assert [c["missing"] for c in groups[0]["copies"]] == [True]
    hit = client.get("/api/search", params={"q": "charlie"}).json()["results"]
    assert all(h["video_id"] != ids["charlie"] for h in hit)
    assert searcher.clip_count == 2                          # index refreshed after the job


def test_api_rescan_is_refused_while_another_job_holds_the_lock(cfg, con, lib):
    from videosearch.joblock import job_lock

    client = TestClient(create_app(cfg, searcher=Searcher(con)), base_url="http://localhost:8700")
    lock = job_lock(cfg.folders.data, "ingest")
    try:
        assert client.post("/api/rescan").status_code == 409
    finally:
        lock.release()


def test_page_has_the_rescan_button():
    web = Path(rescan_mod.__file__).parent / "web"
    html, js = (web / "index.html").read_text(), (web / "app.js").read_text()
    assert 'id="btn-rescan"' in html and "/api/rescan" in js
    assert "innerHTML =" not in js and ".innerHTML" not in js.replace("never innerHTML", "")


# ------------------------------------------------------------------ ingest meets a missing video

def test_ingest_of_a_lost_video_restores_it(cfg, con, media, tmp_path):
    drop(media["red"], cfg.folders.inbox)
    assert Ingest(cfg, con).run().done == 1
    v = con.execute("SELECT * FROM videos").fetchone()
    shutil.move(v["path"], tmp_path / "red.mp4")
    assert rescan(cfg, con).missing == 1

    drop(media["red"], cfg.folders.inbox)
    r = Ingest(cfg, con).run()
    assert (r.restored, r.new, r.duplicates) == (1, 0, 0)
    assert con.execute("SELECT COUNT(*) FROM videos").fetchone()[0] == 1
    v = con.execute("SELECT * FROM videos").fetchone()
    assert not v["missing"] and v["status"] == "done" and Path(v["path"]).exists()
    assert Path(v["path"]).parent == cfg.folders.library
    assert con.execute("SELECT COUNT(*) FROM clips").fetchone()[0] >= 1


def test_renamed_onto_the_name_of_a_deleted_file(cfg, con, lib):
    """A deleted file's name taken by another indexed file (delete B, rename A to B): A moves to
    the name, B's record is flagged missing under a placeholder path instead of failing the
    rescan on the unique path."""
    folder, files, ids = lib
    copy = put(folder, "bravo copy.mp4", files["bravo"].read_bytes(), mtime=OLD - 100)
    dup = index(con, copy, status="duplicate", duplicate_of=ids["bravo"])
    copy.unlink()
    files["alpha"].rename(copy)                    # alpha now under the deleted copy's name
    files["charlie"].unlink()
    files["bravo"].rename(folder / "charlie.mp4")  # bravo under the deleted charlie's name
    r = rescan(cfg, con)
    assert row(con, ids["alpha"])["path"] == str(copy)
    assert row(con, ids["bravo"])["path"] == str(folder / "charlie.mp4")
    assert row(con, ids["charlie"])["missing"] and row(con, dup)["missing"]
    assert row(con, ids["charlie"])["path"] != str(folder / "charlie.mp4")
    assert r.missing == 2
    put(folder, "back.mp4", ("charlie" * 100).encode())  # charlie's file comes back elsewhere
    r = rescan(cfg, con)
    assert r.restored == 1 and row(con, ids["charlie"])["path"] == str(folder / "back.mp4")
