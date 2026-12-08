import sqlite3
from pathlib import Path

import pytest
import sqlite_vec

from videosearch import db
from videosearch.cli import main


def test_fresh_database_is_migrated(tmp_path: Path):
    con = db.connect(tmp_path / "x.db")
    assert db.schema_version(con) == db.SCHEMA_VERSION
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"videos", "clips", "video_stages", "jobs", "meta"} <= tables
    assert con.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_reconnect_is_a_no_op(tmp_path: Path):
    path = tmp_path / "x.db"
    db.connect(path).close()
    con = db.connect(path)
    assert db.schema_version(con) == db.SCHEMA_VERSION


def test_newer_schema_is_refused(tmp_path: Path):
    path = tmp_path / "x.db"
    con = db.connect(path)
    con.execute(f"PRAGMA user_version = {db.SCHEMA_VERSION + 1}")
    con.close()
    with pytest.raises(RuntimeError, match="newer"):
        db.connect(path)


def test_meta_roundtrip():
    con = db.connect(":memory:")
    assert db.get_meta(con, "k") is None
    db.set_meta(con, "k", "1")
    db.set_meta(con, "k", "2")
    assert db.get_meta(con, "k") == "2"


def test_constraints():
    con = db.connect(":memory:")
    insert = "INSERT INTO videos(sha256, path, orig_name, size, mtime, status) VALUES (?,?,?,?,?,?)"
    con.execute(insert, ("h", "/a.mp4", "a.mp4", 1, 0.0, "pending"))
    with pytest.raises(sqlite3.IntegrityError):  # path is unique
        con.execute(insert, ("h", "/a.mp4", "a.mp4", 1, 0.0, "pending"))
    with pytest.raises(sqlite3.IntegrityError):  # status is checked
        con.execute(insert, ("h", "/b.mp4", "b.mp4", 1, 0.0, "bogus"))
    with pytest.raises(sqlite3.IntegrityError):  # foreign keys are on
        con.execute("INSERT INTO clips(video_id, idx, start_s, end_s) VALUES (999, 0, 0, 1)")


def test_cli_init_and_status(config_file: Path, capsys):
    assert main(["-c", str(config_file), "init"]) == 0
    assert f"schema v{db.SCHEMA_VERSION}" in capsys.readouterr().out
    inbox = config_file.parent / "videos/inbox"
    (inbox / "a.mp4").write_bytes(b"x")
    (inbox / "notes.txt").write_text("x")
    assert main(["-c", str(config_file), "status"]) == 0
    out = capsys.readouterr().out
    assert "1 video file(s) waiting" in out
    assert "videos: 0 total" in out


def test_cli_reports_missing_config(tmp_path: Path, capsys):
    assert main(["-c", str(tmp_path / "nope.toml"), "status"]) == 2
    assert "not found" in capsys.readouterr().err


def test_migration_adds_the_nullable_translation_column(tmp_path: Path):
    path = tmp_path / "old.db"
    con = sqlite3.connect(path, isolation_level=None)
    con.enable_load_extension(True)
    sqlite_vec.load(con)
    for version in range(2):                       # a database from before the column existed
        con.executescript(f"BEGIN;\n{db.MIGRATIONS[version]}\nPRAGMA user_version = {version + 1};\nCOMMIT;")
    con.execute("INSERT INTO videos(sha256, path, orig_name, size, mtime) VALUES ('s', 'p', 'n', 1, 0)")
    con.execute("INSERT INTO clips(video_id, idx, start_s, end_s) VALUES (1, 0, 0, 1)")
    con.close()
    con = db.connect(path)
    assert db.schema_version(con) == db.SCHEMA_VERSION
    assert "translation" in {r[1] for r in con.execute("PRAGMA table_info(clips)")}
    assert con.execute("SELECT translation FROM clips").fetchone()[0] is None


def test_migration_adds_heard_column_to_both_keyword_indexes(tmp_path):
    import sqlite3

    import sqlite_vec

    path = tmp_path / "old.db"
    raw = sqlite3.connect(path, isolation_level=None)
    raw.enable_load_extension(True)
    sqlite_vec.load(raw)
    for version in range(12):                        # a database from before the column
        raw.executescript(f"BEGIN;\n{db.MIGRATIONS[version]}\nPRAGMA user_version = {version + 1};\nCOMMIT;")
    raw.execute("INSERT INTO videos(sha256, path, orig_name, size, mtime) VALUES ('s', 'p', 'n.mp4', 1, 0)")
    raw.execute("INSERT INTO clips(video_id, idx, start_s, end_s, transcript, caption, subjects) "
                "VALUES (1, 0, 0, 1, 'hello world', 'a red box', 'box')")
    raw.close()

    con = db.connect(path)
    assert db.schema_version(con) == db.SCHEMA_VERSION >= 13
    assert "heard" in {r[1] for r in con.execute("PRAGMA table_info(clips)")}
    for table in ("clips_fts", "clips_fts_tri"):
        cols = [r[1] for r in con.execute(f"PRAGMA table_info({table})")]
        assert cols == ["transcript", "heard", "ocr_text", "caption", "subjects", "file_name"]

    def hits(table, q):
        return [r[0] for r in con.execute(f"SELECT rowid FROM {table} WHERE {table} MATCH ?", (q,))]

    assert hits("clips_fts", "hello") == [1] and hits("clips_fts", "red") == [1]   # repopulated
    assert hits("clips_fts", "mp4") == [1]                                         # file name kept
    con.execute("UPDATE clips SET heard='zorblat quux'")                           # update trigger
    assert hits("clips_fts", "zorblat") == [1] and hits("clips_fts_tri", "orbla") == [1]
    assert hits("clips_fts", "hello") == [1]
    con.execute("UPDATE clips SET heard='flarn'")
    assert hits("clips_fts", "zorblat") == [] and hits("clips_fts", "flarn") == [1]
    con.execute("INSERT INTO clips(video_id, idx, start_s, end_s, heard) VALUES (1, 1, 1, 2, 'glorp')")
    assert hits("clips_fts", "glorp") == [2] and hits("clips_fts_tri", "glorp") == [2]   # insert trigger
    con.execute("DELETE FROM clips WHERE idx=1")
    assert hits("clips_fts", "glorp") == [] and hits("clips_fts_tri", "glorp") == []
    con.close()
