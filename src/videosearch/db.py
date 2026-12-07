"""SQLite storage: schema, migrations and connection setup.

Full-text (FTS5) and vector (sqlite-vec) tables are added in a later
migration, together with the embedding stage.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

# Each entry migrates the schema from version i to i + 1.
MIGRATIONS: list[str] = [
    # 0 -> 1: core tables
    """
    CREATE TABLE videos (
        id               INTEGER PRIMARY KEY,
        sha256           TEXT    NOT NULL,
        path             TEXT    NOT NULL UNIQUE,   -- current location (WSL path)
        orig_name        TEXT    NOT NULL,          -- file name as found in the inbox
        size             INTEGER NOT NULL,
        mtime            REAL    NOT NULL,
        duration         REAL,
        fps              REAL,
        width            INTEGER,
        height           INTEGER,
        vcodec           TEXT,
        acodec           TEXT,
        speech_lang      TEXT,
        speech_lang_prob REAL,
        speech_langs     TEXT,                      -- JSON list of other languages found
        text_lang        TEXT,
        status           TEXT    NOT NULL DEFAULT 'pending'
                         CHECK (status IN ('pending', 'processing', 'done', 'failed', 'duplicate')),
        duplicate_of     INTEGER REFERENCES videos(id),
        pipeline_version TEXT,
        error            TEXT,
        added_at         TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
        ingested_at      TEXT
    );
    CREATE INDEX videos_sha256 ON videos(sha256);
    CREATE INDEX videos_status ON videos(status);

    CREATE TABLE clips (
        id         INTEGER PRIMARY KEY,
        video_id   INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
        idx        INTEGER NOT NULL,
        start_s    REAL    NOT NULL,
        end_s      REAL    NOT NULL,
        transcript TEXT,
        ocr_text   TEXT,
        caption    TEXT,
        thumb_path TEXT,
        UNIQUE (video_id, idx)
    );

    -- Per-stage "done" markers so an interrupted run resumes where it stopped.
    CREATE TABLE video_stages (
        video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
        stage    TEXT    NOT NULL,
        version  TEXT    NOT NULL,
        done_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
        PRIMARY KEY (video_id, stage)
    );

    CREATE TABLE jobs (
        id          INTEGER PRIMARY KEY,
        kind        TEXT NOT NULL,
        started_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
        finished_at TEXT,
        status      TEXT NOT NULL DEFAULT 'running'
                    CHECK (status IN ('running', 'done', 'stopped', 'failed')),
        limit_files INTEGER,
        until_time  TEXT,
        counts      TEXT,                           -- JSON
        error       TEXT
    );

    CREATE TABLE meta (
        key   TEXT PRIMARY KEY,
        value TEXT
    );
    """,
]

SCHEMA_VERSION = len(MIGRATIONS)


def connect(path: str | Path) -> sqlite3.Connection:
    """Open (creating if needed) and migrate the database."""
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, isolation_level=None)  # explicit transactions only
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.execute("PRAGMA busy_timeout = 5000")
    if str(path) != ":memory:":
        con.execute("PRAGMA journal_mode = WAL")
        con.execute("PRAGMA synchronous = NORMAL")
    migrate(con)
    return con


def schema_version(con: sqlite3.Connection) -> int:
    return con.execute("PRAGMA user_version").fetchone()[0]


def migrate(con: sqlite3.Connection) -> None:
    current = schema_version(con)
    if current > SCHEMA_VERSION:
        raise RuntimeError(
            f"database schema v{current} is newer than this program (v{SCHEMA_VERSION})"
        )
    for version in range(current, SCHEMA_VERSION):
        # executescript() commits first, so wrap the step in its own transaction.
        con.executescript(
            f"BEGIN;\n{MIGRATIONS[version]}\nPRAGMA user_version = {version + 1};\nCOMMIT;"
        )


def get_meta(con: sqlite3.Connection, key: str, default: str | None = None) -> str | None:
    row = con.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row[0] if row else default


def set_meta(con: sqlite3.Connection, key: str, value: str) -> None:
    con.execute(
        "INSERT INTO meta(key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )
