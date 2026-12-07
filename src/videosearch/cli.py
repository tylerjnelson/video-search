"""Command-line entry point: `videosearch <command>`."""

from __future__ import annotations

import argparse
import logging
import sys

from . import __version__, db
from .config import Config, ConfigError, ensure_folders, load_config
from .inbox import video_files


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

    waiting = len(video_files(cfg.folders.inbox))
    print(f"inbox: {waiting} video file(s) waiting")
    print(f"videos: {sum(counts.values())} total", end="")
    if counts:
        print(" (" + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) + ")", end="")
    print(f"\nclips: {clips}")
    return 0


def setup_logging(cfg: Config, verbose: bool) -> None:
    # Debug output only from this package; libraries (HTTP clients, model loaders)
    # stay at INFO.
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    logging.getLogger("videosearch").setLevel(logging.DEBUG)
    console = logging.StreamHandler()
    console.setLevel(logging.DEBUG if verbose else logging.INFO)
    console.setFormatter(logging.Formatter("%(message)s"))
    cfg.folders.logs.mkdir(parents=True, exist_ok=True)
    logfile = logging.FileHandler(cfg.folders.logs / "ingest.log", encoding="utf-8")
    logfile.setLevel(logging.DEBUG)
    logfile.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root.addHandler(console)
    root.addHandler(logfile)


def cmd_ingest(args: argparse.Namespace) -> int:
    from .ingest import Ingest

    cfg = load_config(args.config)
    ensure_folders(cfg)
    setup_logging(cfg, args.verbose)
    limit = cfg.ingest.default_limit if args.limit is None else args.limit
    con = db.connect(cfg.folders.db_path)
    try:
        r = Ingest(cfg, con).run(limit=limit or None)
    finally:
        con.close()
    print(
        f"done {r.done}, new {r.new}, resumed {r.resumed}, duplicates {r.duplicates}, "
        f"failed {r.failed}; still copying {r.waiting}, changed while hashing {r.changed}, "
        f"left for next run {r.left_for_next_run}"
    )
    for name in r.failures:
        print(f"  failed: {name} (see _failed/{name}.log)")
    return 1 if r.failed else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="videosearch", description=__doc__)
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("-c", "--config", help="path to config.toml")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="create folders and the database").set_defaults(func=cmd_init)
    sub.add_parser("status", help="show inbox and index counts").set_defaults(func=cmd_status)

    ing = sub.add_parser("ingest", help="process ready files in the inbox")
    ing.add_argument("--limit", type=int, help="max files this run (default from config; 0 = no limit)")
    ing.add_argument("-v", "--verbose", action="store_true", help="debug output")
    ing.set_defaults(func=cmd_ingest)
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
