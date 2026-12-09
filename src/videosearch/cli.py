"""Command-line entry point: `videosearch <command>`."""

from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

from . import __version__, db
from .config import Config, ConfigError, ensure_folders, load_config
from .inbox import failed_count, video_files
from .joblock import JobBusy, job_lock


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
    rows = con.execute("SELECT status, COUNT(*) AS n FROM videos WHERE missing=0 "
                       "GROUP BY status").fetchall()
    counts = {r["status"]: r["n"] for r in rows}
    if "failed" in counts:
        counts["failed"] = failed_count(con)     # only files still in _failed
        if not counts["failed"]:
            del counts["failed"]
    missing = con.execute("SELECT COUNT(*) FROM videos WHERE missing=1").fetchone()[0]
    clips = con.execute("SELECT COUNT(*) FROM clips").fetchone()[0]
    from .ingest import out_of_date
    from .neardup import counts as neardup_counts

    possible, _ = neardup_counts(con)

    stale = out_of_date(con)
    clips_no_vector = con.execute(
        "SELECT COUNT(*) FROM clips c JOIN videos v ON v.id=c.video_id "
        "WHERE v.status='done' AND v.duplicate_of IS NULL AND v.missing=0 "
        "AND NOT EXISTS (SELECT 1 FROM clip_vec WHERE clip_id=c.id)").fetchone()[0]
    con.close()

    waiting = len(video_files(cfg.folders.inbox))
    print(f"inbox: {waiting} video file(s) waiting")
    print(f"videos: {sum(counts.values())} total", end="")
    if counts:
        print(" (" + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) + ")", end="")
    print(f"\nclips: {clips}")
    if possible:
        print(f"possible duplicates: {possible} pair(s) (`videosearch neardup -v` lists them)")
    if missing:
        print(f"missing from the library: {missing} video(s) (file not found; run "
              "`videosearch rescan` after moving or restoring them)")
    if any(stale.values()):
        every = len(set().union(*stale.values()))
        print("out of date (videos): " + ", ".join(f"{name} {len(ids)}" for name, ids in stale.items())
              + f"; {every} file(s) in all (run `videosearch upgrade`)")
    if clips_no_vector:
        print(f"clips without a vector: {clips_no_vector}")
    return 0


def _quiet_libraries(record: logging.LogRecord) -> bool:
    """Console filter: library messages (HTTP clients, model loaders) only from WARNING up."""
    return record.name.startswith("videosearch") or record.levelno >= logging.WARNING


def setup_logging(cfg: Config, verbose: bool) -> None:
    # Debug output only from this package; libraries stay at INFO, and reach
    # the console only from WARNING up (the log file keeps their INFO lines).
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    logging.getLogger("videosearch").setLevel(logging.DEBUG)
    console = logging.StreamHandler()
    console.setLevel(logging.DEBUG if verbose else logging.INFO)
    console.addFilter(_quiet_libraries)
    console.setFormatter(logging.Formatter("%(message)s"))
    cfg.folders.logs.mkdir(parents=True, exist_ok=True)
    logfile = logging.FileHandler(cfg.folders.logs / "ingest.log", encoding="utf-8")
    logfile.setLevel(logging.DEBUG)
    logfile.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root.addHandler(console)
    root.addHandler(logfile)


def parse_until(value: str, now: float | None = None) -> float:
    """`HH:MM` (local time) -> epoch seconds of its next occurrence after `now`."""
    try:
        hh, mm = (int(x) for x in value.split(":"))
        if not (0 <= hh < 24 and 0 <= mm < 60):
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected HH:MM (24-hour), got {value!r}") from None
    now_dt = datetime.fromtimestamp(time.time() if now is None else now)
    target = now_dt.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if target <= now_dt:
        target += timedelta(days=1)
    return target.timestamp()


@contextmanager
def ctrl_c_stops(stop):
    """First Ctrl-C asks the run to stop after the current file; a second one aborts."""
    def handler(signum, frame):
        if stop.requested:
            raise KeyboardInterrupt
        stop.requested = True
        print("\nstopping after the current file (Ctrl-C again to abort now)",
              file=sys.stderr, flush=True)

    try:
        old = signal.signal(signal.SIGINT, handler)
    except ValueError:  # not the main thread: leave Ctrl-C alone
        yield
        return
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, old)


def _make_stop(args: argparse.Namespace):
    from .ingest import StopSignal

    stop = StopSignal(deadline=args.until)
    if args.until is not None:
        print(f"time limit: stops after the file in progress at "
              f"{datetime.fromtimestamp(args.until):%a %H:%M}", flush=True)
    return stop


def _print_stopped(reason: str | None) -> None:
    if reason:
        print(f"stopped early ({reason}); run again to continue where it stopped")


def cmd_ingest(args: argparse.Namespace) -> int:
    from .ingest import Ingest

    cfg = load_config(args.config)
    ensure_folders(cfg)
    setup_logging(cfg, args.verbose)
    limit = cfg.ingest.default_limit if args.limit is None else args.limit
    lock = job_lock(cfg.folders.data, "ingest")
    stop = _make_stop(args)
    con = db.connect(cfg.folders.db_path)
    try:
        with ctrl_c_stops(stop):
            r = Ingest(cfg, con, stop=stop).run(limit=limit or None)
    finally:
        con.close()
        lock.release()
    print(
        f"done {r.done}, new {r.new}, resumed {r.resumed}, duplicates {r.duplicates}, "
        f"failed {r.failed}; still copying {r.waiting}, changed while hashing {r.changed}, "
        f"part-way (resume next run) {r.unfinished}, left for next run {r.left_for_next_run}"
    )
    _print_possible(r.possible_duplicates)
    for name in r.failures:
        print(f"  failed: {name} (see _failed/{name}.log)")
    _print_stopped(r.stopped)
    return 1 if r.failed else 0


def _video_ref(con, ref: str) -> int:
    """Id of the video named by an id or a file name (ConfigError when unknown or ambiguous)."""
    if ref.isdigit():
        rows = con.execute("SELECT id FROM videos WHERE id=?", (int(ref),)).fetchall()
    else:
        rows = [r for r in con.execute(
            "SELECT id, path, orig_name, duplicate_of FROM videos ORDER BY id")
            if ref in (Path(r["path"]).name, r["orig_name"])]
        originals = [r for r in rows if r["duplicate_of"] is None]
        rows = originals or rows
    if not rows:
        raise ConfigError(f"no video with id or file name {ref!r}")
    if len(rows) > 1:
        raise ConfigError(f"{len(rows)} videos are named {ref!r}; use an id: "
                          + ", ".join(str(r["id"]) for r in rows))
    return rows[0]["id"]


def cmd_tags(args: argparse.Namespace) -> int:
    from . import tags as tagmod

    cfg = load_config(args.config)
    ensure_folders(cfg)
    con = db.connect(cfg.folders.db_path)
    try:
        vid = _video_ref(con, args.video)
        try:
            current = tagmod.get_tags(con, vid) or []
            tags = current
            if args.set is not None:
                tags = tagmod.normalize_tags(args.set)
            tags = tagmod.normalize_tags([*tags, *(args.add or [])])
            drop = set(tagmod.normalize_tags(args.remove or []))
            tags = [t for t in tags if t not in drop]
            if args.set is not None or args.add or args.remove:
                tags = tagmod.set_tags(con, cfg.folders.sidecars, vid, tags)
        except ValueError as e:
            raise ConfigError(str(e)) from None
    finally:
        con.close()
    print(", ".join(tags) if tags else "(no tags)")
    return 0


def cmd_notes(args: argparse.Namespace) -> int:
    from . import notes as notemod

    cfg = load_config(args.config)
    ensure_folders(cfg)
    con = db.connect(cfg.folders.db_path)
    try:
        vid = _video_ref(con, args.video)
        try:
            if args.clear:
                text = notemod.set_notes(con, cfg.folders.sidecars, vid, "")
            elif args.set is not None:
                text = notemod.set_notes(con, cfg.folders.sidecars, vid, args.set)
            else:
                text = notemod.get_notes(con, vid)
        except ValueError as e:
            raise ConfigError(str(e)) from None
    finally:
        con.close()
    print(text or "(no notes)")
    return 0


def cmd_confirmed(args: argparse.Namespace) -> int:
    from . import confirmed as confmod

    cfg = load_config(args.config)
    ensure_folders(cfg)
    con = db.connect(cfg.folders.db_path)
    try:
        vid = _video_ref(con, args.video)
        if args.remove:
            for q in args.remove:
                confmod.unconfirm(con, cfg.folders.sidecars, vid, q)
        items = confmod.list_confirmed(con, vid) or []
    finally:
        con.close()
    for it in items:
        print(f"{it['query']}\t(saved {it['created_at']})")
    if not items:
        print("(no confirmed queries)")
    return 0


def cmd_caption(args: argparse.Namespace) -> int:
    from .ingest import Ingest

    cfg = load_config(args.config)
    ensure_folders(cfg)
    setup_logging(cfg, args.verbose)
    lock = job_lock(cfg.folders.data, "caption")
    stop = _make_stop(args)
    con = db.connect(cfg.folders.db_path)
    try:
        with ctrl_c_stops(stop):
            r = Ingest(cfg, con, stop=stop).backfill("caption", limit=args.limit or None)
    finally:
        con.close()
        lock.release()
    print(f"captioned {r.done}, failed {r.failed}, missing from library {r.missing}, "
          f"left for next run {r.left_for_next_run}")
    for name in r.failures:
        print(f"  failed: {name} (see logs/ingest.log)")
    _print_stopped(r.stopped)
    return 1 if r.failed else 0


def cmd_subjects(args: argparse.Namespace) -> int:
    from .ingest import Ingest

    cfg = load_config(args.config)
    ensure_folders(cfg)
    setup_logging(cfg, args.verbose)
    lock = job_lock(cfg.folders.data, "subjects")
    stop = _make_stop(args)
    con = db.connect(cfg.folders.db_path)
    try:
        with ctrl_c_stops(stop):
            r = Ingest(cfg, con, stop=stop).backfill("subjects", limit=args.limit or None)
    finally:
        con.close()
        lock.release()
    print(f"subjects for {r.done} video(s), failed {r.failed}, missing from library "
          f"{r.missing}, left for next run {r.left_for_next_run}")
    for name in r.failures:
        print(f"  failed: {name} (see logs/ingest.log)")
    _print_stopped(r.stopped)
    return 1 if r.failed else 0


def cmd_actions(args: argparse.Namespace) -> int:
    from .ingest import Ingest

    cfg = load_config(args.config)
    ensure_folders(cfg)
    setup_logging(cfg, args.verbose)
    lock = job_lock(cfg.folders.data, "actions")
    stop = _make_stop(args)
    con = db.connect(cfg.folders.db_path)
    try:
        with ctrl_c_stops(stop):
            r = Ingest(cfg, con, stop=stop).backfill("actions", limit=args.limit or None)
    finally:
        con.close()
        lock.release()
    print(f"actions for {r.done} video(s), failed {r.failed}, missing from library "
          f"{r.missing}, left for next run {r.left_for_next_run}")
    for name in r.failures:
        print(f"  failed: {name} (see logs/ingest.log)")
    _print_stopped(r.stopped)
    return 1 if r.failed else 0


def cmd_names(args: argparse.Namespace) -> int:
    """Back-fill the characters stage, then the names stage (each loads its own model)."""
    from .ingest import Ingest

    cfg = load_config(args.config)
    ensure_folders(cfg)
    setup_logging(cfg, args.verbose)
    lock = job_lock(cfg.folders.data, "names")
    stop = _make_stop(args)
    con = db.connect(cfg.folders.db_path)
    results = []
    try:
        with ctrl_c_stops(stop):
            ing = Ingest(cfg, con, stop=stop)
            for stage in ("characters", "names"):
                r = ing.backfill(stage, limit=args.limit or None)
                results.append((stage, r))
                if r.stopped:
                    break
    finally:
        con.close()
        lock.release()
    for stage, r in results:
        print(f"{stage} for {r.done} video(s), failed {r.failed}, missing from library "
              f"{r.missing}, left for next run {r.left_for_next_run}")
        for name in r.failures:
            print(f"  failed: {name} (see logs/ingest.log)")
    _print_stopped(results[-1][1].stopped)
    return 1 if any(r.failed for _, r in results) else 0


def cmd_embed(args: argparse.Namespace) -> int:
    from .ingest import Ingest

    cfg = load_config(args.config)
    ensure_folders(cfg)
    setup_logging(cfg, args.verbose)
    lock = job_lock(cfg.folders.data, "embed")
    stop = _make_stop(args)
    con = db.connect(cfg.folders.db_path)
    try:
        with ctrl_c_stops(stop):
            r = Ingest(cfg, con, stop=stop).backfill("embed", limit=args.limit or None)
    finally:
        con.close()
        lock.release()
    print(f"embedded {r.done}, failed {r.failed}, missing from library {r.missing}, "
          f"left for next run {r.left_for_next_run}")
    for name in r.failures:
        print(f"  failed: {name} (see logs/ingest.log)")
    _print_stopped(r.stopped)
    return 1 if r.failed else 0


def cmd_audio(args: argparse.Namespace) -> int:
    from .ingest import Ingest

    cfg = load_config(args.config)
    ensure_folders(cfg)
    setup_logging(cfg, args.verbose)
    lock = job_lock(cfg.folders.data, "audio")
    stop = _make_stop(args)
    con = db.connect(cfg.folders.db_path)
    try:
        with ctrl_c_stops(stop):
            r = Ingest(cfg, con, stop=stop).backfill("audio", limit=args.limit or None)
    finally:
        con.close()
        lock.release()
    print(f"audio notes for {r.done} video(s), failed {r.failed}, missing from library "
          f"{r.missing}, left for next run {r.left_for_next_run}")
    for name in r.failures:
        print(f"  failed: {name} (see logs/ingest.log)")
    _print_stopped(r.stopped)
    return 1 if r.failed else 0


def cmd_transcribe(args: argparse.Namespace) -> int:
    from .ingest import Ingest

    cfg = load_config(args.config)
    ensure_folders(cfg)
    setup_logging(cfg, args.verbose)
    lock = job_lock(cfg.folders.data, "transcribe")
    stop = _make_stop(args)
    con = db.connect(cfg.folders.db_path)
    try:
        with ctrl_c_stops(stop):
            r = Ingest(cfg, con, stop=stop).backfill("transcribe", limit=args.limit or None)
    finally:
        con.close()
        lock.release()
    print(f"transcribed {r.done} video(s), failed {r.failed}, missing from library "
          f"{r.missing}, left for next run {r.left_for_next_run}")
    for name in r.failures:
        print(f"  failed: {name} (see logs/ingest.log)")
    _print_stopped(r.stopped)
    return 1 if r.failed else 0


def cmd_translate(args: argparse.Namespace) -> int:
    from .ingest import Ingest

    cfg = load_config(args.config)
    ensure_folders(cfg)
    setup_logging(cfg, args.verbose)
    lock = job_lock(cfg.folders.data, "translate")
    stop = _make_stop(args)
    con = db.connect(cfg.folders.db_path)
    try:
        with ctrl_c_stops(stop):
            r = Ingest(cfg, con, stop=stop).backfill("translate", limit=args.limit or None)
    finally:
        con.close()
        lock.release()
    print(f"translated {r.done} video(s), failed {r.failed}, missing from library "
          f"{r.missing}, left for next run {r.left_for_next_run}")
    for name in r.failures:
        print(f"  failed: {name} (see logs/ingest.log)")
    _print_stopped(r.stopped)
    return 1 if r.failed else 0


def cmd_upgrade(args: argparse.Namespace) -> int:
    from .ingest import Ingest

    cfg = load_config(args.config)
    ensure_folders(cfg)
    setup_logging(cfg, args.verbose)
    lock = job_lock(cfg.folders.data, "upgrade")
    stop = _make_stop(args)
    con = db.connect(cfg.folders.db_path)
    try:
        with ctrl_c_stops(stop):
            r = Ingest(cfg, con, stop=stop).upgrade(limit=args.limit or None)
    finally:
        con.close()
        lock.release()
    ran = ", ".join(f"{name} {n}" for name, n in r.stages.items()) or "nothing to do"
    print(f"upgraded {r.done} file(s) ({ran}), failed {r.failed}, missing from library "
          f"{r.missing}, left for next run {r.left_for_next_run}")
    _print_possible(r.possible_duplicates)
    for name in r.failures:
        print(f"  failed: {name} (see logs/ingest.log)")
    _print_stopped(r.stopped)
    return 1 if r.failed else 0


def _print_possible(n: int) -> None:
    if n:
        print(f"{n} possible duplicate pair(s) flagged (see the Manage tab, or "
              "`videosearch neardup -v`)")


def cmd_neardup(args: argparse.Namespace) -> int:
    from . import neardup
    from .neardup import run

    cfg = load_config(args.config)
    ensure_folders(cfg)
    setup_logging(cfg, False)
    lock = job_lock(cfg.folders.data, "neardup")
    con = db.connect(cfg.folders.db_path)
    try:
        r = run(cfg, con, all_videos=args.all)
        listed = []
        names = {}
        if args.verbose:
            names = {row["id"]: row["path"] for row in con.execute("SELECT id, path FROM videos")}
            listed = con.execute(
                f"SELECT n.id, n.score, n.video_a, n.video_b {neardup.VISIBLE_PAIRS} "
                "ORDER BY n.score DESC").fetchall()
    finally:
        con.close()
        lock.release()
    print(f"compared {r.checked} of {r.videos} video(s) with the library ({r.candidates} candidate "
          f"pair(s) scored): {r.flagged_new} newly flagged, {r.flagged} possible duplicate "
          f"pair(s) in all, {r.dismissed} dismissed; {r.seconds:.1f} s")
    if args.verbose:
        for row in listed:
            print(f"  {row['score']:.3f}  {names[row['video_a']]}  |  {names[row['video_b']]}")
    return 0


def cmd_rescan(args: argparse.Namespace) -> int:
    from .rescan import rescan

    cfg = load_config(args.config)
    ensure_folders(cfg)
    setup_logging(cfg, False)
    lock = job_lock(cfg.folders.data, "rescan")
    con = db.connect(cfg.folders.db_path)
    again = None
    try:
        r = rescan(cfg, con)
        if r.rematched or r.new_duplicates or r.restored:     # the user's moves are known now
            from . import groups
            again = groups.update_quietly(cfg, con)
    finally:
        con.close()
        lock.release()
    print(f"checked {r.checked} indexed video(s): unchanged {r.unchanged}, moved or renamed "
          f"{r.rematched}, missing {r.missing}, restored {r.restored}, new duplicates "
          f"{r.new_duplicates}, unindexed {r.unindexed}")
    print(f"read {r.hashed} file(s) to hash them, {r.skipped_recent} skipped (changed too "
          f"recently), {r.seconds:.1f} s")
    if again is not None and again.moved:
        print(f"automatic grouping moved {again.moved} file(s) (`videosearch regroup` shows how)")
    if args.verbose:
        for old, new in r.moved:
            print(f"  moved: {old} -> {new}")
        for path in r.missing_paths:
            print(f"  missing: {path}")
        for path in r.duplicate_paths:
            print(f"  new duplicate: {path}")
    for path in r.unindexed_paths:
        print(f"  unindexed: {path}")
    if r.unindexed_paths:
        print("unindexed files are not in the index; move them to the inbox to ingest them")
    return 0


def cmd_regroup(args: argparse.Namespace) -> int:
    from . import groups

    cfg = load_config(args.config)
    ensure_folders(cfg)
    setup_logging(cfg, False)
    if not cfg.groups.enabled:
        print("automatic grouping is turned off ([groups] enabled = false); nothing to do")
        return 0
    lock = job_lock(cfg.folders.data, "regroup")
    con = db.connect(cfg.folders.db_path)
    try:
        r = groups.run(cfg, con, dry_run=args.dry_run)
    finally:
        con.close()
        lock.release()
    verb = "would move" if args.dry_run else "moved"
    print(f"{r.videos} video(s) in {r.groups} group folder(s): {verb} {r.moved} file(s) "
          f"({r.copies_moved} copies of originals, {r.to_unsorted} to the unsorted folder), "
          f"{r.new_groups} new group(s), {r.splits} split(s), {r.renamed} folder(s) renamed"
          + ("" if args.dry_run else f", {r.removed_folders} empty folder(s) removed")
          + f"; {r.failed} failed; {r.seconds:.1f} s")
    for g in r.new_group_list:
        print(f"  new group: {g['name']} ({g['size']} videos)")
    for g in r.rename_list:
        print(f"  renamed: {g['from']} -> {g['to']} ({g['size']} videos)")
    for g in r.split_list:
        print(f"  split: {g['from']} -> {g['to']} ({g['size']} videos)")
    if args.verbose:
        for m in r.moves:
            print(f"  {m['reason']}: {m['file']}: {m['from'] or '(library)'} -> {m['to']}")
        for name in r.removed_list:
            print(f"  removed empty folder: {name}")
    for f in r.failures:
        print(f"  failed: {f}")
    if args.dry_run:
        print("dry run: no file or database record was changed")
    return 0


def cmd_forget_missing(args: argparse.Namespace) -> int:
    from . import manage

    cfg = load_config(args.config)
    ensure_folders(cfg)
    setup_logging(cfg, False)
    lock = job_lock(cfg.folders.data, "forget")
    con = db.connect(cfg.folders.db_path)
    try:
        rows = manage.missing_videos(con)
        if not rows:
            print("no missing videos")
            return 0
        print(f"{len(rows)} video(s) whose file was not found at the last rescan:")
        for r in rows:
            kind = "copy" if r["duplicate_of"] is not None else "original"
            print(f"  {r['path']}  ({kind})")
        print("Forgetting removes them from the index and deletes their thumbnails and other "
              "index data; no video file is touched.")
        if not args.yes:
            try:
                answer = input("Forget them? [y/N] ")
            except EOFError:
                answer = ""
            if answer.strip().lower() not in ("y", "yes"):
                print("nothing forgotten")
                return 0
        r = manage.forget_all(cfg, con)
    finally:
        con.close()
        lock.release()
    print(f"forgot {len(r.forgotten)} video(s), removed {r.sidecars_removed} sidecar folder(s)")
    if r.skipped:
        print(f"{len(r.skipped)} kept: a copy is still in the library (run `videosearch rescan`)")
    return 0


def cmd_experiment(args: argparse.Namespace) -> int:
    from . import experiment as ex

    cfg = load_config(args.config)
    ensure_folders(cfg)
    setup_logging(cfg, args.verbose)
    if args.what == "embed" and args.name not in ex.VARIANTS:
        raise ConfigError(f"unknown variant {args.name!r} (available: {', '.join(ex.VARIANTS)})")
    lock = job_lock(cfg.folders.data, f"experiment {args.what}")
    stop = _make_stop(args)
    con = db.connect(cfg.folders.db_path)
    try:
        with ctrl_c_stops(stop):
            runs = {"caption2": ex.run_caption2, "caption-visual": ex.run_caption_visual,
                    "speech-summary": ex.run_speech_summary,
                    "speech-tr": ex.run_speech_tr}
            if args.what == "speech-wtr":
                r = ex.run_speech_wtr(cfg, con, stop, args.limit or None, args.force,
                                      whisper_model=args.model)
            elif args.what in runs:
                r = runs[args.what](cfg, con, stop, args.limit or None, args.force)
            else:
                r = ex.run_embed(cfg, con, args.name, stop, args.limit or None, args.force)
    finally:
        con.close()
        lock.release()
    per_clip = f"{r.seconds / r.clips:.2f} s per clip" if r.clips else "-"
    vram = f", peak VRAM {r.peak_vram_mb:.0f} MB" if r.peak_vram_mb else ""
    print(f"{args.what}: {r.done} video(s) / {r.clips} clip(s) done in {r.seconds:.1f} s "
          f"({per_clip}; model load {r.load_seconds:.1f} s{vram}); already done {r.skipped}, "
          f"failed {r.failed}, missing from library {r.missing}, left for next run "
          f"{r.left_for_next_run}")
    for name in r.failures:
        print(f"  failed: {name} (see logs/ingest.log)")
    _print_stopped(r.stopped)
    return 1 if r.failed else 0


def _mmss(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 60}:{s % 60:02d}"


def _one_line_text(text: str, width: int = 110) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[:width - 1] + "…"


def _one_line(r, width: int = 110) -> str:
    return _one_line_text(r.snippet if r.snippet_is_match else (r.caption or r.snippet or ""), width)


def cmd_search(args: argparse.Namespace) -> int:
    from .search import Searcher

    cfg = load_config(args.config)
    searcher = Searcher.from_config(cfg, device="cpu" if args.cpu else "cuda")
    results = searcher.search(args.query, limit=args.limit, lang=args.lang, all_matches=args.all)
    timings = {k: round(v * 1000, 1) for k, v in searcher.timings.items()}
    if args.json:
        print(json.dumps({"query": args.query, "lang": args.lang, "device": searcher.device,
                          "timings_ms": timings, "all": args.all, "hidden": searcher.hidden,
                          "results": [r.to_dict() for r in results]},
                         ensure_ascii=False, indent=2))
        return 0
    if not results:
        if args.all or not searcher.hidden:
            print("no matches")
        else:
            print(f"no good matches ({searcher.hidden} weaker clip(s) hidden; use --all to show them)")
        return 0
    for i, r in enumerate(results, 1):
        langs = f"{r.speech_lang or '-'}/{r.text_lang or '-'}"
        extra = (f" +{r.more_total} more" if r.more_total else "") + (
            f" dup x{len(r.duplicates)}" if r.has_duplicates else "")
        sim = f"{r.similarity:.2f}" if r.similarity is not None else "  - "
        print(f"{i:>2}  match {sim}  {r.file_name}  {_mmss(r.start)}–{_mmss(r.end)}  "
              f"[{langs}]{extra}")
        line = _one_line(r)
        if line:
            print(f"      {line}")
        if r.translation:
            print(f"      English: {_one_line_text(r.translation)}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from . import eval as ev
    from .search import Searcher

    names = [n for part in (args.variants or list(ev.DEFAULT_VARIANTS)) for n in part.split(",") if n]
    unknown = [n for n in names if n not in ev.VARIANTS]
    if unknown:
        raise ConfigError(f"unknown variant(s): {', '.join(unknown)} "
                          f"(available: {', '.join(ev.VARIANTS)})")
    cfg = load_config(args.config)
    con = db.connect(cfg.folders.db_path)
    try:
        queries, errors = ev.load_query_file(args.file, con)
    finally:
        con.close()
    for e in errors:
        print(f"{args.file}: {e}", file=sys.stderr)
    if not queries:
        raise ConfigError("no usable queries in the file")
    searcher = Searcher.from_config(cfg, device="cpu" if args.cpu else "cuda")
    variants = [ev.VARIANTS[n] for n in dict.fromkeys(names)]
    report = ev.run(searcher, queries, variants)
    print(f"{len(queries)} queries ({len(errors)} skipped), {searcher.clip_count} clips\n")
    print(ev.format_summary(report))
    first = next(iter(report))
    print(f"\nPer query ({first}):\n")
    print(ev.format_queries(report[first]["queries"]))
    if args.json:
        out = {"file": str(args.file), "skipped": [{"line": e.line, "message": e.message}
                                                    for e in errors], "variants": report}
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"\nwrote {args.json}")
    return 0


def check_loopback(host: str) -> None:
    """The service has no login, so it only listens on the loopback interface."""
    import ipaddress

    try:
        ok = host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        ok = False
    if not ok:
        raise ConfigError(f"refusing to listen on {host!r}: the service only binds to a "
                          "loopback address (127.0.0.1, ::1 or localhost)")


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .search import Searcher
    from .service import create_app

    cfg = load_config(args.config)
    host = args.host or cfg.search.host
    port = args.port or cfg.search.port
    check_loopback(host)
    ensure_folders(cfg)
    setup_logging(cfg, args.verbose)
    db.connect(cfg.folders.db_path).close()   # create / migrate before serving
    searcher = Searcher(cfg.folders.db_path, sidecars=cfg.folders.sidecars)
    shown = "localhost" if host in ("127.0.0.1", "::1") else host
    # The hint only makes sense in a console window (the .bat), not under systemd.
    hint = " \u2014 close this window to stop" if sys.stdout.isatty() else ""
    print(f"Video search running at http://{shown}:{port}{hint}", flush=True)
    print(f"{searcher.clip_count} clip(s) loaded", flush=True)
    uvicorn.run(create_app(cfg, searcher=searcher, port=port), host=host, port=port,
                log_level="info", access_log=False)
    return 0


def cmd_shortcut(args: argparse.Namespace) -> int:
    from pathlib import Path

    from . import shortcut

    cfg = load_config(args.config)
    if cfg.source is None:
        raise ConfigError("no config file found; give one with --config")
    project = Path(args.project).resolve() if args.project else Path(__file__).resolve().parents[2]
    try:
        written = shortcut.generate(
            distro=args.distro, project=project, config=cfg.source.resolve(),
            port=cfg.search.port, data_dir=cfg.folders.data,
            out=Path(args.out) if args.out else None,
            start_menu=args.start_menu, desktop=args.desktop)
    except shortcut.ShortcutError as e:
        raise ConfigError(str(e)) from None
    for p in written:
        print(f"wrote {p}")
    return 0


def cmd_autostart(args: argparse.Namespace) -> int:
    from . import autostart

    a = autostart.Autostart()
    try:
        if args.action == "status":
            cfg = load_config(args.config)
            return 0 if a.status(cfg.search.port) else 1
        if args.action == "remove":
            a.remove(args.include_wsl_startup)
            return 0
        cfg = load_config(args.config)
        a.install(cfg.source, cfg.search.port, args.wsl_at_login)
    except autostart.AutostartError as e:
        raise ConfigError(str(e)) from None
    return 0


UNTIL_HELP = ("stop at this local time (next occurrence), after the file in progress; "
              "the rest resumes on the next run")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="videosearch", description=__doc__)
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("-c", "--config", help="path to config.toml")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="create folders and the database").set_defaults(func=cmd_init)
    sub.add_parser("status", help="show inbox and index counts").set_defaults(func=cmd_status)

    ing = sub.add_parser("ingest", help="process ready files in the inbox")
    ing.add_argument("--limit", type=int, help="max files this run (default from config; 0 = no limit)")
    ing.add_argument("--until", type=parse_until, metavar="HH:MM", help=UNTIL_HELP)
    ing.add_argument("-v", "--verbose", action="store_true", help="debug output")
    ing.set_defaults(func=cmd_ingest)

    tg = sub.add_parser("tags", help="show or change a video's manual tags (phrases search matches, "
                                     "e.g. a song title or an inside joke)")
    tg.add_argument("video", help="video id or file name")
    tg.add_argument("--set", metavar="TAGS", help='replace all tags with this comma-separated list ("" clears)')
    tg.add_argument("--add", action="append", metavar="TAG", help="add a tag (repeatable)")
    tg.add_argument("--remove", action="append", metavar="TAG", help="remove a tag (repeatable)")
    tg.set_defaults(func=cmd_tags)

    nt = sub.add_parser("notes", help="show or change a video's notes (free text search matches by "
                                      "meaning and words)")
    nt.add_argument("video", help="video id or file name")
    ng = nt.add_mutually_exclusive_group()
    ng.add_argument("--set", metavar="TEXT", help="replace the notes with this text")
    ng.add_argument("--clear", action="store_true", help="remove the notes")
    nt.set_defaults(func=cmd_notes)

    cf = sub.add_parser("confirmed", help="list a video's confirmed queries (searches saved with "
                                          "\"this is the video I wanted\"), or remove some")
    cf.add_argument("video", help="video id or file name")
    cf.add_argument("--remove", action="append", metavar="QUERY", help="remove a confirmed query (repeatable)")
    cf.set_defaults(func=cmd_confirmed)

    cap = sub.add_parser("caption", help="add missing or out-of-date visual captions to library files")
    cap.add_argument("--limit", type=int, help="max files this run (0 = no limit)")
    cap.add_argument("--until", type=parse_until, metavar="HH:MM", help=UNTIL_HELP)
    cap.add_argument("-v", "--verbose", action="store_true", help="debug output")
    cap.set_defaults(func=cmd_caption)

    sbj = sub.add_parser("subjects", help="add missing main-subject lists (cat, man, minecraft, ...) "
                                          "to library files")
    sbj.add_argument("--limit", type=int, help="max files this run (0 = no limit)")
    sbj.add_argument("--until", type=parse_until, metavar="HH:MM", help=UNTIL_HELP)
    sbj.add_argument("-v", "--verbose", action="store_true", help="debug output")
    sbj.set_defaults(func=cmd_subjects)

    act = sub.add_parser("actions", help="add missing action phrases (dog running, woman singing, ...) "
                                         "and the mouth check to library files")
    act.add_argument("--limit", type=int, help="max files this run (0 = no limit)")
    act.add_argument("--until", type=parse_until, metavar="HH:MM", help=UNTIL_HELP)
    act.add_argument("-v", "--verbose", action="store_true", help="debug output")
    act.set_defaults(func=cmd_actions)

    nms = sub.add_parser("names", help="add missing character tags and recognised names (characters, "
                                       "people, games, shows, brands, logos) to library files")
    nms.add_argument("--limit", type=int, help="max files this run (0 = no limit)")
    nms.add_argument("--until", type=parse_until, metavar="HH:MM", help=UNTIL_HELP)
    nms.add_argument("-v", "--verbose", action="store_true", help="debug output")
    nms.set_defaults(func=cmd_names)

    emb = sub.add_parser("embed", help="add missing or out-of-date clip embeddings to library files")
    emb.add_argument("--limit", type=int, help="max files this run (0 = no limit)")
    emb.add_argument("--until", type=parse_until, metavar="HH:MM", help=UNTIL_HELP)
    emb.add_argument("-v", "--verbose", action="store_true", help="debug output")
    emb.set_defaults(func=cmd_embed)

    aud = sub.add_parser("audio", help="add missing audio notes (language, speech rate, loudness, "
                                       "sound tags) to library files")
    aud.add_argument("--limit", type=int, help="max files this run (0 = no limit)")
    aud.add_argument("--until", type=parse_until, metavar="HH:MM", help=UNTIL_HELP)
    aud.add_argument("-v", "--verbose", action="store_true", help="debug output")
    aud.set_defaults(func=cmd_audio)

    trs = sub.add_parser("transcribe", help="transcribe library files again with both speech models "
                                            "(the clips keep their boundaries and ids; run "
                                            "`upgrade` to redo the stages that build on the speech)")
    trs.add_argument("--limit", type=int, help="max files this run (0 = no limit)")
    trs.add_argument("--until", type=parse_until, metavar="HH:MM", help=UNTIL_HELP)
    trs.add_argument("-v", "--verbose", action="store_true", help="debug output")
    trs.set_defaults(func=cmd_transcribe)

    trn = sub.add_parser("translate", help="add missing English translations of non-English speech "
                                           "to library files")
    trn.add_argument("--limit", type=int, help="max files this run (0 = no limit)")
    trn.add_argument("--until", type=parse_until, metavar="HH:MM", help=UNTIL_HELP)
    trn.add_argument("-v", "--verbose", action="store_true", help="debug output")
    trn.set_defaults(func=cmd_translate)

    upg = sub.add_parser("upgrade", help="bring library files up to date: run the out-of-date "
                                         "transcribe, translate, audio, caption, names, subjects, actions, characters and embed stages, in that order")
    upg.add_argument("--limit", type=int, help="max files this run (0 = no limit)")
    upg.add_argument("--until", type=parse_until, metavar="HH:MM", help=UNTIL_HELP)
    upg.add_argument("-v", "--verbose", action="store_true", help="debug output")
    upg.set_defaults(func=cmd_upgrade)

    nd = sub.add_parser("neardup", help="flag possible duplicates (re-encoded or resized copies "
                                        "with different hashes) by clip-vector similarity; only "
                                        "the database changes")
    nd.add_argument("--all", action="store_true", help="compare every video again, not just the "
                                                      "ones not checked yet")
    nd.add_argument("-v", "--verbose", action="store_true", help="list the flagged pairs")
    nd.set_defaults(func=cmd_neardup)

    rsc = sub.add_parser("rescan", help="re-match moved or renamed library files by hash and "
                                        "mark lost ones as missing (only the database changes)")
    rsc.add_argument("-v", "--verbose", action="store_true", help="list moved, missing and new "
                                                                 "duplicate files")
    rsc.set_defaults(func=cmd_rescan)

    rg = sub.add_parser("regroup", help="sort library videos into group subfolders by their main subject "
                                        "(moves files; see [groups] in the config)")
    rg.add_argument("--dry-run", action="store_true", help="show the planned moves, new groups "
                                                           "splits and renames; change nothing")
    rg.add_argument("-v", "--verbose", action="store_true", help="list every move")
    rg.set_defaults(func=cmd_regroup)

    fm = sub.add_parser("forget-missing", help="remove the videos flagged missing by a rescan from "
                                               "the index (and their thumbnails and index data); "
                                               "video files are never touched")
    fm.add_argument("-y", "--yes", action="store_true", help="do not ask for confirmation")
    fm.set_defaults(func=cmd_forget_missing)

    exp = sub.add_parser("experiment", help="experiments on top of the index (nothing in the "
                                            "default pipeline changes)")
    exp_sub = exp.add_subparsers(dest="what", required=True)
    for what, text in (("caption2", "second caption per clip that also sees transcript, "
                                    "on-screen text and audio notes"),
                       ("caption-visual", "visual-only caption per clip (frames, no transcript)"),
                       ("speech-summary", "text-only summary of each clip's transcript"),
                       ("speech-tr", "English rendering of non-English speech only"),
                       ("speech-wtr", "Whisper's own English translation of non-English speech"),
                       ("embed", "re-embed every clip with a different text part")):
        e = exp_sub.add_parser(what, help=text)
        if what == "embed":
            e.add_argument("--name", required=True, help="variant: audio, rich, composed, composed_novis, composed_nosum, composed_tr, "
                                                   "composed_wtr or composed_wtr_turbo")
        if what == "speech-wtr":
            e.add_argument("--model", choices=("large-v3", "large-v3-turbo"), default="large-v3",
                           help="Whisper model (default large-v3; large-v3-turbo was not trained "
                                "to translate)")
        e.add_argument("--limit", type=int, help="max files this run (0 = no limit)")
        e.add_argument("--force", action="store_true", help="redo files that already have output")
        e.add_argument("--until", type=parse_until, metavar="HH:MM", help=UNTIL_HELP)
        e.add_argument("-v", "--verbose", action="store_true", help="debug output")
        e.set_defaults(func=cmd_experiment)

    sea = sub.add_parser("search", help="search the library")
    sea.add_argument("query", help='describe what you look for; "quoted text" also matches the exact phrase')
    sea.add_argument("-n", "--limit", type=int, default=20, help="max videos (default 20)")
    sea.add_argument("--lang", help="only videos whose speech or on-screen text language is this code")
    sea.add_argument("--all", action="store_true", help="also show weak matches (no relevance cutoff)")
    sea.add_argument("--cpu", action="store_true", help="embed the query on the CPU")
    sea.add_argument("--json", action="store_true", help="print results as JSON")
    sea.set_defaults(func=cmd_search)

    evl = sub.add_parser("eval", help="measure search quality on a file of queries with known answers")
    evl.add_argument("file", help="query file (see eval/queries.example.txt)")
    evl.add_argument("--variants", nargs="+", metavar="NAME",
                     help="variants to compare (default: default, vector, hybrid, keyword, hybrid_equal; the "
                          "experiments audio, rich, composed, composed_novis, composed_nosum, composed_tr, composed_wtr, composed_wtr_turbo and their _hybrid forms need `experiment embed`); "
                          "the per-query table is for the first one")
    evl.add_argument("--json", metavar="PATH", help="write all results as JSON")
    evl.add_argument("--cpu", action="store_true", help="embed the queries on the CPU")
    evl.set_defaults(func=cmd_eval)

    srv = sub.add_parser("serve", help="run the local search service (API and web page)")
    srv.add_argument("--host", help="loopback address to listen on (default from config)")
    srv.add_argument("--port", type=int, help="port (default from config, 8700)")
    srv.add_argument("-v", "--verbose", action="store_true", help="debug output")
    srv.set_defaults(func=cmd_serve)

    sho = sub.add_parser("shortcut", help="generate the Windows start shortcut (.bat)")
    sho.add_argument("--out", metavar="DIR", help="folder for the .bat (default: the data folder)")
    sho.add_argument("--start-menu", action="store_true", help="also write it to the Start Menu")
    sho.add_argument("--desktop", action="store_true", help="also write it to the Desktop")
    sho.add_argument("--distro", help="WSL distro name (default: $WSL_DISTRO_NAME)")
    sho.add_argument("--project", metavar="DIR", help="project folder (default: this checkout)")
    sho.set_defaults(func=cmd_shortcut)

    aut = sub.add_parser("autostart", help="start the service at Windows login (systemd + keep-alive)")
    aut.add_argument("action", choices=["install", "remove", "status"])
    aut.add_argument("--wsl-at-login", action="store_true",
                     help="with install: also create the Startup shortcut that starts WSL at "
                          "Windows login and keeps it running")
    aut.add_argument("--include-wsl-startup", action="store_true",
                     help="with remove: also stop the keep-alive and delete the \"Start WSL\" "
                          "Startup shortcut")
    aut.add_argument("-c", "--config", default=argparse.SUPPRESS, help="path to config.toml")
    aut.set_defaults(func=cmd_autostart)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ConfigError as e:
        print(f"videosearch: {e}", file=sys.stderr)
        return 2
    except JobBusy as e:
        print(f"videosearch: {e}; wait for it to finish (or stop it) and try again", file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        print("\nvideosearch: aborted; the file in progress starts its current stage again "
              "on the next run", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
