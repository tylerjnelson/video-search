"""Command-line entry point: `videosearch <command>`."""

from __future__ import annotations

import argparse
import sys

from . import __version__, db
from .config import ConfigError, ensure_folders, load_config

VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".wmv", ".gif"}


def cmd_init(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    ensure_folders(cfg)
    con = db.connect(cfg.folders.db_path)
    print(f"config:   {cfg.source}")
    print(f"inbox:    {cfg.folders.inbox}")
    print(f"library:  {cfg.folders.library}")
    print(f"data:     {cfg.folders.data}")
    print(f"database: schema v{db.schema_version(con)}")
    con.close()
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    con = db.connect(cfg.folders.db_path)
    rows = con.execute("SELECT status, COUNT(*) AS n FROM videos GROUP BY status").fetchall()
    counts = {r["status"]: r["n"] for r in rows}
    clips = con.execute("SELECT COUNT(*) FROM clips").fetchone()[0]
    con.close()

    inbox = cfg.folders.inbox
    waiting = (
        sum(1 for p in inbox.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
        if inbox.is_dir()
        else 0
    )
    print(f"inbox: {waiting} video file(s) waiting")
    print(f"videos: {sum(counts.values())} total", end="")
    if counts:
        print(" (" + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) + ")", end="")
    print(f"\nclips: {clips}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="videosearch", description=__doc__)
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("-c", "--config", help="path to config.toml")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="create folders and the database").set_defaults(func=cmd_init)
    sub.add_parser("status", help="show inbox and index counts").set_defaults(func=cmd_status)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ConfigError as e:
        print(f"videosearch: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
