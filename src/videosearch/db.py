"""SQLite storage: schema, migrations and connection setup.

Besides the core tables there are two FTS5 indexes (`clips_fts`, `clips_fts_tri`)
that triggers keep in step with `clips` and the file name, and a sqlite-vec table
(`clip_vec`) holding one vector per clip. Every connection loads sqlite-vec,
since the clip delete trigger writes to `clip_vec`.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import sqlite_vec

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
    # 1 -> 2: keyword indexes (kept in sync by triggers) and clip vectors
    """
    CREATE VIRTUAL TABLE clips_fts USING fts5(
        transcript, ocr_text, caption, file_name,
        tokenize = 'unicode61 remove_diacritics 2'
    );
    CREATE VIRTUAL TABLE clips_fts_tri USING fts5(
        transcript, ocr_text, caption, file_name,
        tokenize = 'trigram'
    );
    -- float32 on disk in the DB; the float16 copy lives in the embed sidecar.
    CREATE VIRTUAL TABLE clip_vec USING vec0(clip_id INTEGER PRIMARY KEY, embedding float[2048]);

    -- rowid of both FTS tables is clips.id
    CREATE TRIGGER clips_fts_ai AFTER INSERT ON clips BEGIN
        INSERT INTO clips_fts(rowid, transcript, ocr_text, caption, file_name)
            SELECT new.id, new.transcript, new.ocr_text, new.caption,
                   (SELECT orig_name FROM videos WHERE id = new.video_id);
        INSERT INTO clips_fts_tri(rowid, transcript, ocr_text, caption, file_name)
            SELECT new.id, new.transcript, new.ocr_text, new.caption,
                   (SELECT orig_name FROM videos WHERE id = new.video_id);
    END;
    CREATE TRIGGER clips_fts_au AFTER UPDATE OF transcript, ocr_text, caption ON clips BEGIN
        DELETE FROM clips_fts WHERE rowid = old.id;
        DELETE FROM clips_fts_tri WHERE rowid = old.id;
        INSERT INTO clips_fts(rowid, transcript, ocr_text, caption, file_name)
            SELECT new.id, new.transcript, new.ocr_text, new.caption,
                   (SELECT orig_name FROM videos WHERE id = new.video_id);
        INSERT INTO clips_fts_tri(rowid, transcript, ocr_text, caption, file_name)
            SELECT new.id, new.transcript, new.ocr_text, new.caption,
                   (SELECT orig_name FROM videos WHERE id = new.video_id);
    END;
    CREATE TRIGGER clips_fts_ad AFTER DELETE ON clips BEGIN
        DELETE FROM clips_fts WHERE rowid = old.id;
        DELETE FROM clips_fts_tri WHERE rowid = old.id;
        DELETE FROM clip_vec WHERE clip_id = old.id;
    END;
    CREATE TRIGGER videos_fts_name AFTER UPDATE OF orig_name ON videos BEGIN
        UPDATE clips_fts SET file_name = new.orig_name
            WHERE rowid IN (SELECT id FROM clips WHERE video_id = new.id);
        UPDATE clips_fts_tri SET file_name = new.orig_name
            WHERE rowid IN (SELECT id FROM clips WHERE video_id = new.id);
    END;

    -- Clips that exist already.
    INSERT INTO clips_fts(rowid, transcript, ocr_text, caption, file_name)
        SELECT c.id, c.transcript, c.ocr_text, c.caption, v.orig_name
        FROM clips c JOIN videos v ON v.id = c.video_id;
    INSERT INTO clips_fts_tri(rowid, transcript, ocr_text, caption, file_name)
        SELECT c.id, c.transcript, c.ocr_text, c.caption, v.orig_name
        FROM clips c JOIN videos v ON v.id = c.video_id;
    """,
    # 2 -> 3: English translation of non-English speech per clip (not in the keyword indexes)
    """
    ALTER TABLE clips ADD COLUMN translation TEXT;
    """,
    # 3 -> 4: a library file that is no longer found (set by `rescan`; the index is kept, so a
    # file put back is searchable again without re-ingesting)
    """
    ALTER TABLE videos ADD COLUMN missing INTEGER NOT NULL DEFAULT 0;
    """,
    # 4 -> 5: near-duplicate pairs (video_a < video_b) and which videos were compared already
    """
    CREATE TABLE near_duplicates (
        id       INTEGER PRIMARY KEY,
        video_a  INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
        video_b  INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
        score    REAL    NOT NULL,
        status   TEXT    NOT NULL DEFAULT 'flagged' CHECK (status IN ('flagged', 'dismissed')),
        found_at TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
        CHECK (video_a < video_b),
        UNIQUE (video_a, video_b)
    );
    CREATE INDEX near_duplicates_b ON near_duplicates(video_b);
    CREATE TABLE near_dup_checked (
        video_id INTEGER PRIMARY KEY REFERENCES videos(id) ON DELETE CASCADE,
        embed_at TEXT    NOT NULL           -- the embed run this video was compared for
    );
    """,
    # 5 -> 6: automatic grouping into subfolders. `group_locked` is set when the user moved the file
    # into a group folder (never moved automatically after that); `group_moves` logs the moves
    # the program made (folder names relative to the library; '' is the library folder itself).
    """
    ALTER TABLE videos ADD COLUMN group_locked INTEGER NOT NULL DEFAULT 0;
    CREATE TABLE group_moves (
        id          INTEGER PRIMARY KEY,
        video_id    INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
        from_folder TEXT    NOT NULL,
        to_folder   TEXT    NOT NULL,
        reason      TEXT    NOT NULL,
        moved_at    TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
    );
    CREATE INDEX group_moves_video ON group_moves(video_id);
    """,
    # 6 -> 7: main subjects per clip (comma-separated canonical terms, most prominent first) and
    # a `subjects` column in both keyword indexes, so the FTS tables and their triggers are rebuilt.
    """
    ALTER TABLE clips ADD COLUMN subjects TEXT;

    DROP TRIGGER clips_fts_ai;
    DROP TRIGGER clips_fts_au;
    DROP TRIGGER clips_fts_ad;
    DROP TRIGGER videos_fts_name;
    DROP TABLE clips_fts;
    DROP TABLE clips_fts_tri;
    CREATE VIRTUAL TABLE clips_fts USING fts5(
        transcript, ocr_text, caption, subjects, file_name,
        tokenize = 'unicode61 remove_diacritics 2'
    );
    CREATE VIRTUAL TABLE clips_fts_tri USING fts5(
        transcript, ocr_text, caption, subjects, file_name,
        tokenize = 'trigram'
    );
    CREATE TRIGGER clips_fts_ai AFTER INSERT ON clips BEGIN
        INSERT INTO clips_fts(rowid, transcript, ocr_text, caption, subjects, file_name)
            SELECT new.id, new.transcript, new.ocr_text, new.caption, new.subjects,
                   (SELECT orig_name FROM videos WHERE id = new.video_id);
        INSERT INTO clips_fts_tri(rowid, transcript, ocr_text, caption, subjects, file_name)
            SELECT new.id, new.transcript, new.ocr_text, new.caption, new.subjects,
                   (SELECT orig_name FROM videos WHERE id = new.video_id);
    END;
    CREATE TRIGGER clips_fts_au AFTER UPDATE OF transcript, ocr_text, caption, subjects ON clips BEGIN
        DELETE FROM clips_fts WHERE rowid = old.id;
        DELETE FROM clips_fts_tri WHERE rowid = old.id;
        INSERT INTO clips_fts(rowid, transcript, ocr_text, caption, subjects, file_name)
            SELECT new.id, new.transcript, new.ocr_text, new.caption, new.subjects,
                   (SELECT orig_name FROM videos WHERE id = new.video_id);
        INSERT INTO clips_fts_tri(rowid, transcript, ocr_text, caption, subjects, file_name)
            SELECT new.id, new.transcript, new.ocr_text, new.caption, new.subjects,
                   (SELECT orig_name FROM videos WHERE id = new.video_id);
    END;
    CREATE TRIGGER clips_fts_ad AFTER DELETE ON clips BEGIN
        DELETE FROM clips_fts WHERE rowid = old.id;
        DELETE FROM clips_fts_tri WHERE rowid = old.id;
        DELETE FROM clip_vec WHERE clip_id = old.id;
    END;
    CREATE TRIGGER videos_fts_name AFTER UPDATE OF orig_name ON videos BEGIN
        UPDATE clips_fts SET file_name = new.orig_name
            WHERE rowid IN (SELECT id FROM clips WHERE video_id = new.id);
        UPDATE clips_fts_tri SET file_name = new.orig_name
            WHERE rowid IN (SELECT id FROM clips WHERE video_id = new.id);
    END;
    INSERT INTO clips_fts(rowid, transcript, ocr_text, caption, subjects, file_name)
        SELECT c.id, c.transcript, c.ocr_text, c.caption, c.subjects, v.orig_name
        FROM clips c JOIN videos v ON v.id = c.video_id;
    INSERT INTO clips_fts_tri(rowid, transcript, ocr_text, caption, subjects, file_name)
        SELECT c.id, c.transcript, c.ocr_text, c.caption, c.subjects, v.orig_name
        FROM clips c JOIN videos v ON v.id = c.video_id;
    """,
    # 7 -> 8: manual tags per video (normalised phrases joined by ", "; the sidecar file
    # `tags.json` holds the same list and survives a database rebuild).
    """
    ALTER TABLE videos ADD COLUMN tags TEXT;
    """,
    # 8 -> 9: confirmed queries ("this is the video I wanted"). `vec` is the query's float32
    # embedding (embed.DIMS values), NULL until the searcher has embedded it; `clip_idx` is the
    # durable reference to the confirmed clip, `clip_id` may go stale when a video is re-ingested.
    """
    CREATE TABLE confirmed_queries (
        id         INTEGER PRIMARY KEY,
        video_id   INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
        clip_id    INTEGER,
        clip_idx   INTEGER,
        query      TEXT    NOT NULL,
        norm       TEXT    NOT NULL,
        vec        BLOB,
        created_at TEXT    NOT NULL,
        UNIQUE (video_id, norm)
    );
    """,
    # 9 -> 10: actions per clip ("dog running, woman singing", phrases joined by ", ") and the
    # mouth check (NULL unknown, 0 no, 1 yes). Not in the keyword indexes.
    """
    ALTER TABLE clips ADD COLUMN actions TEXT;
    ALTER TABLE clips ADD COLUMN mouth INTEGER;
    """,
    # 10 -> 11: named things per clip: `names` (a vision model's answer: characters, people,
    # games, shows, brands, "x, y" joined by ", ") and `characters` (the image tagger's character
    # tags as search names). NULL = the stage has not run. Not in the keyword indexes.
    """
    ALTER TABLE clips ADD COLUMN names TEXT;
    ALTER TABLE clips ADD COLUMN characters TEXT;
    """,
    # 11 -> 12: free-text notes per video (`videos.notes`, mirrored to the sidecar `notes.json`)
    # and the pieces of a note that are embedded for the meaning match. `vec` is the piece's
    # float32 query-embedder vector (embed.DIMS values), NULL until the searcher has embedded it.
    """
    ALTER TABLE videos ADD COLUMN notes TEXT;
    CREATE TABLE note_pieces (
        id       INTEGER PRIMARY KEY,
        video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
        idx      INTEGER NOT NULL,
        text     TEXT    NOT NULL,
        vec      BLOB,
        UNIQUE (video_id, idx)
    );
    """,
    # 12 -> 13: words the second speech model heard that the main transcript lacks (`heard`),
    # as a column of both keyword indexes, so the FTS tables and their triggers are rebuilt.
    """
    ALTER TABLE clips ADD COLUMN heard TEXT;

    DROP TRIGGER clips_fts_ai;
    DROP TRIGGER clips_fts_au;
    DROP TRIGGER clips_fts_ad;
    DROP TRIGGER videos_fts_name;
    DROP TABLE clips_fts;
    DROP TABLE clips_fts_tri;
    CREATE VIRTUAL TABLE clips_fts USING fts5(
        transcript, heard, ocr_text, caption, subjects, file_name,
        tokenize = 'unicode61 remove_diacritics 2'
    );
    CREATE VIRTUAL TABLE clips_fts_tri USING fts5(
        transcript, heard, ocr_text, caption, subjects, file_name,
        tokenize = 'trigram'
    );
    CREATE TRIGGER clips_fts_ai AFTER INSERT ON clips BEGIN
        INSERT INTO clips_fts(rowid, transcript, heard, ocr_text, caption, subjects, file_name)
            SELECT new.id, new.transcript, new.heard, new.ocr_text, new.caption, new.subjects,
                   (SELECT orig_name FROM videos WHERE id = new.video_id);
        INSERT INTO clips_fts_tri(rowid, transcript, heard, ocr_text, caption, subjects, file_name)
            SELECT new.id, new.transcript, new.heard, new.ocr_text, new.caption, new.subjects,
                   (SELECT orig_name FROM videos WHERE id = new.video_id);
    END;
    CREATE TRIGGER clips_fts_au AFTER UPDATE OF transcript, heard, ocr_text, caption, subjects ON clips BEGIN
        DELETE FROM clips_fts WHERE rowid = old.id;
        DELETE FROM clips_fts_tri WHERE rowid = old.id;
        INSERT INTO clips_fts(rowid, transcript, heard, ocr_text, caption, subjects, file_name)
            SELECT new.id, new.transcript, new.heard, new.ocr_text, new.caption, new.subjects,
                   (SELECT orig_name FROM videos WHERE id = new.video_id);
        INSERT INTO clips_fts_tri(rowid, transcript, heard, ocr_text, caption, subjects, file_name)
            SELECT new.id, new.transcript, new.heard, new.ocr_text, new.caption, new.subjects,
                   (SELECT orig_name FROM videos WHERE id = new.video_id);
    END;
    CREATE TRIGGER clips_fts_ad AFTER DELETE ON clips BEGIN
        DELETE FROM clips_fts WHERE rowid = old.id;
        DELETE FROM clips_fts_tri WHERE rowid = old.id;
        DELETE FROM clip_vec WHERE clip_id = old.id;
    END;
    CREATE TRIGGER videos_fts_name AFTER UPDATE OF orig_name ON videos BEGIN
        UPDATE clips_fts SET file_name = new.orig_name
            WHERE rowid IN (SELECT id FROM clips WHERE video_id = new.id);
        UPDATE clips_fts_tri SET file_name = new.orig_name
            WHERE rowid IN (SELECT id FROM clips WHERE video_id = new.id);
    END;
    INSERT INTO clips_fts(rowid, transcript, heard, ocr_text, caption, subjects, file_name)
        SELECT c.id, c.transcript, c.heard, c.ocr_text, c.caption, c.subjects, v.orig_name
        FROM clips c JOIN videos v ON v.id = c.video_id;
    INSERT INTO clips_fts_tri(rowid, transcript, heard, ocr_text, caption, subjects, file_name)
        SELECT c.id, c.transcript, c.heard, c.ocr_text, c.caption, c.subjects, v.orig_name
        FROM clips c JOIN videos v ON v.id = c.video_id;
    """,
]

SCHEMA_VERSION = len(MIGRATIONS)


def connect(path: str | Path) -> sqlite3.Connection:
    """Open (creating if needed) and migrate the database."""
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, isolation_level=None)  # explicit transactions only
    con.row_factory = sqlite3.Row
    con.enable_load_extension(True)
    sqlite_vec.load(con)
    con.enable_load_extension(False)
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
