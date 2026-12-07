"""Automatic grouping of library videos into subfolders, by what is in them.

The folder is the group: a video's group is the first path component under the library folder.
Files directly in the library folder, or in the unsorted folder (`[groups] unsorted_folder`),
are "unsorted". Each regroup run does this, with nothing for the user to approve:

1. **Subject profile.** Every clip has subjects (`clips.subjects`: canonical nouns, most
   prominent first). A subject's weight in a clip is its position weight (1.0, 0.6, 0.4, 0.3,
   0.2) times the clip's share of the video's duration (equal shares when a duration is missing);
   the weights are summed over the clips. The **primary subject** is the heaviest one (ties: the
   one that appears first, then alphabetical order). When the primary is very generic (`GENERIC`:
   "person", "man", "video game" ...) and a specific subject has at least `GENERIC_RATIO` of its
   weight, the specific one is primary. A video whose subjects are all generic keeps a generic
   primary. A video with no subjects at all (the stage has not run yet) is never moved.
2. **Group key.** Each folder's key is the most common primary subject of its members (locked
   members count). It is derived on every run. A folder named "<key> <other subject>" that
   holds videos with that other subject is a split folder and has the two-part key.
3. **Assignment.** An unlocked video stays in its folder when the folder's key is among its
   subjects with at least `DECENT` of the primary's weight. Otherwise it goes to the folder
   whose key is its primary subject (a two-part folder first, when the video has the second
   subject too). If there is none and at least `min_group_size` such videos exist, they form a
   new folder named after the subject. Else a video goes to a folder keyed by another of its
   subjects with decent weight, else the folder of its primary's broad category
   (`subjects.CATEGORIES`; created when `min_group_size` leftover videos share the category; it
   keeps a video only while that video's own subject has no folder and too few peers), else any
   folder keyed by a decent secondary subject (a generic one too), else it is unsorted.
4. **Big folders.** A folder above `max_group_size` gives the members that share its most common
   secondary subject to a new folder "<key> <secondary>" (when both parts keep at least
   `min_group_size`); repeated while needed and possible. Locked members never move; a two-part
   folder is not split further.
5. **Near-duplicates together.** Videos of a pair in `near_duplicates` (flagged or dismissed: both
   mean "very alike") end up in one folder: a locked video, or one without subjects, keeps its
   folder and the other follows it; otherwise the higher id follows the lower id. Chains are
   joined (union-find). A real folder is preferred over the unsorted folder as the common one.

The assignment repeats in memory (at most `MAX_ROUNDS` times) until nothing changes, then the
files move, so a second run on unchanged data plans no moves. The result is deterministic (videos
are processed in id order).

Before planning, an existing folder whose key is clear (at least two members have it as primary, and it is
the strongest folder of that key), which holds no locked video and is not named
after the key yet, is renamed to the key subject's name instead of moving its files (a name
that is taken gets " 2", " 3" ...). The rename is one `os.rename` of the folder plus one database
transaction for every path inside; a folder that cannot be renamed (a file in it is open in a
player) is left alone and logged.

Exact-duplicate records follow their original into the same folder (unless the user put that
copy somewhere himself: such a copy is locked). Files move with `fsutil.move_unique`, never
overwriting; the database path and the `group_moves` row change in one transaction; a move that
fails (a file open in a player) is logged and left for the next run. A folder the run emptied is
removed with `os.rmdir` (so a folder holding anything else stays); the unsorted folder never is.
A user's own move into a group folder sets `group_locked` (done by rescan); a move into the
unsorted folder or the library folder clears it.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .config import FAILED_DIRNAME, Config
from .fsutil import move_unique
from .subjects import CATEGORIES, category_of, split_subjects

log = logging.getLogger(__name__)

MAX_ROUNDS = 4       # in-memory assignment rounds per run
MAX_NAME = 40        # characters of a folder name

POSITION_WEIGHTS = (1.0, 0.6, 0.4, 0.3, 0.2)   # weight of the 1st, 2nd ... subject in a clip
# Subjects too general to name a folder when something specific is present. Kept small on purpose.
GENERIC = frozenset({"person", "man", "woman", "child", "character", "animal", "video game"})
GENERIC_RATIO = 0.5   # a specific subject needs this share of a generic primary's weight to replace it
DECENT = 0.4          # share of the primary's weight that makes another subject count for a folder
RENAME_MIN = 2        # members with the key as primary subject that a folder needs to be renamed

# --------------------------------------------------------------------------- folders and names

def group_of(cfg: Config, path: str | os.PathLike) -> str | None:
    """The group folder of a library file: the first path component under the library folder;
    "" for unsorted (the library folder itself or the unsorted folder); None when the file is
    outside the library or in a hidden or `_failed` folder (never regrouped)."""
    try:
        parts = Path(path).relative_to(cfg.folders.library).parts
    except ValueError:
        return None
    if len(parts) <= 1:
        return ""
    first = parts[0]
    if first.startswith(".") or first == FAILED_DIRNAME:
        return None
    if first.casefold() == cfg.groups.unsorted_folder.casefold():
        return ""
    return first


def top_folder(cfg: Config, path: str | os.PathLike) -> str:
    """The folder name under the library as it is on disk ("" for the library folder itself)."""
    try:
        parts = Path(path).relative_to(cfg.folders.library).parts
    except ValueError:
        return ""
    return parts[0] if len(parts) > 1 else ""


_ILLEGAL = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]')
RESERVED = frozenset({"CON", "PRN", "AUX", "NUL"}
                     | {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)})


def sanitize_folder_name(name: str, max_len: int = MAX_NAME) -> str:
    """A Windows-safe folder name from free text; "" when nothing usable is left.

    Illegal characters (`<>:"/\\|?*`, control characters) become spaces, a leading dot,
    underscore or space is dropped (`_` is reserved for the unsorted folder, a dot hides a folder),
    the name is cut to `max_len` (at a word if it can), has no trailing dot or space, and a
    reserved device name (CON, NUL, COM1 ...) gets " group" appended."""
    s = re.sub(r"\s+", " ", _ILLEGAL.sub(" ", name or "")).strip().lstrip("._ ")
    if len(s) > max_len:
        cut = s[:max_len]
        if " " in cut and cut.rfind(" ") >= max_len // 2 and s[max_len] != " ":
            cut = cut[:cut.rfind(" ")]
        s = cut
    s = s.rstrip(". ")
    if s.split(".")[0].strip().upper() in RESERVED:
        s = f"{s} group"
    return s


def unique_folder_name(base: str, taken: set[str]) -> str:
    """`base`, or `base 2`, `base 3` ... when its lower-case form is in `taken`."""
    if base.casefold() not in taken:
        return base
    n = 2
    while f"{base} {n}".casefold() in taken:
        n += 1
    return f"{base} {n}"


def fallback_name(taken: set[str]) -> str:
    n = 1
    while f"group {n}" in taken:
        n += 1
    return f"group {n}"


# --------------------------------------------------------------------------- subject profiles

@dataclass(frozen=True)
class Profile:
    """A video's subjects: weight per subject and the chosen primary subject."""
    weights: dict[str, float]
    primary: str

    def has(self, subject: str) -> bool:
        """The subject counts for this video: at least `DECENT` of the primary's weight, and a
        generic subject only when it is the primary (a "man" folder is not for every video that
        has a man somewhere in it)."""
        if subject != self.primary and subject in GENERIC:
            return False
        return self.weights.get(subject, 0.0) >= DECENT * self.weights[self.primary]

    def others(self) -> list[str]:
        """The other subjects that count, heaviest first (ties: alphabetical)."""
        out = [s for s in self.weights if s != self.primary and self.has(s)]
        return sorted(out, key=lambda s: (-round(self.weights[s], 9), s))


def build_profile(clips: list[tuple[float | None, list[str]]]) -> Profile | None:
    """The profile from `(duration, subjects)` of each clip, in order; None without subjects."""
    clips = [(d, subs) for d, subs in clips if subs]
    if not clips:
        return None
    if all(d is not None and d > 0 for d, _ in clips):
        total = sum(d for d, _ in clips)
        shares = [d / total for d, _ in clips]
    else:
        shares = [1.0 / len(clips)] * len(clips)
    weights: dict[str, float] = {}
    rank: dict[str, int] = {}
    for share, (_, subs) in zip(shares, clips):
        for pos, s in enumerate(subs):
            w = POSITION_WEIGHTS[min(pos, len(POSITION_WEIGHTS) - 1)]
            weights[s] = weights.get(s, 0.0) + w * share
            rank.setdefault(s, len(rank))

    def order(s: str):
        return (-round(weights[s], 9), rank[s], s)

    primary = min(weights, key=order)
    if primary in GENERIC:
        specific = [s for s in weights if s not in GENERIC
                    and weights[s] >= GENERIC_RATIO * weights[primary]]
        if specific:
            primary = min(specific, key=order)
    return Profile(weights, primary)


# --------------------------------------------------------------------------- planning

@dataclass(frozen=True)
class Params:
    min_size: int
    max_size: int

    @classmethod
    def of(cls, cfg: Config) -> "Params":
        return cls(cfg.groups.min_group_size, cfg.groups.max_group_size)


@dataclass(frozen=True)
class Vid:
    id: int
    group: str                  # folder now ("" unsorted)
    locked: bool
    profile: Profile | None

    @property
    def fixed(self) -> bool:
        """Never moved by the planner: locked by the user, or no subjects yet."""
        return self.locked or self.profile is None


@dataclass
class Plan:
    labels: dict[int, str]                                           # video id -> final folder
    created: dict[str, tuple[str, str | None]] = field(default_factory=dict)
    # new folder -> ("new", None) or ("split", the folder it was split from)
    near_dup_moved: set[int] = field(default_factory=set)


Key = tuple[str, ...]


def _members(vids: list[Vid], label: dict[int, str]) -> dict[str, list[Vid]]:
    out: dict[str, list[Vid]] = {}
    for v in vids:
        out.setdefault(label[v.id], []).append(v)
    return out


def derive_keys(by_folder: dict[str, list[Vid]], forced: dict[str, Key]) -> dict[str, Key]:
    """Folder -> key: `(subject,)`, or `(subject, other)` for a folder named after both. Folders
    without any member that has subjects have no key."""
    keys: dict[str, Key] = {}
    for folder, members in by_folder.items():
        if not folder:
            continue
        if folder in forced:
            keys[folder] = forced[folder]
            continue
        counts = Counter(v.profile.primary for v in members if v.profile)
        if not counts:
            continue
        for cat in CATEGORIES:                      # a folder named after a category, mostly of it
            if _named_for(folder, (cat,)) and 2 * sum(
                    n for s, n in counts.items() if category_of(s) == cat) >= sum(counts.values()):
                keys[folder] = (cat,)
                break
        if folder in keys:
            continue
        main = min(counts, key=lambda s: (-counts[s], s))
        key: Key = (main,)
        extra = sorted({s for v in members if v.profile for s in v.profile.weights
                        if s != main and v.profile.has(s)})
        for s in extra:
            if folder.casefold() == sanitize_folder_name(f"{main} {s}").casefold():
                key = (main, s)
                break
        keys[folder] = key
    return keys


def _named_for(folder: str, key: Key) -> bool:
    """The folder's name is the key's (or the key's with " 2", " 3" ... after it)."""
    base = sanitize_folder_name(" ".join(key)).casefold()
    return bool(base) and re.fullmatch(re.escape(base) + r"( \d+)?", folder.casefold()) is not None


def _fits(key: Key, prof: Profile, category_ok: bool = False) -> bool:
    """The folder's key is among the video's subjects, or (`category_ok`) it is the broad
    category of the video's primary subject."""
    if all(prof.has(s) for s in key):
        return True
    return category_ok and len(key) == 1 and category_of(prof.primary) == key[0]


def _strength(members: list[Vid], key: Key) -> int:
    """How many members have the key's subject (or, for a category folder, a subject of that
    category) as primary."""
    cat = key[0] in CATEGORIES and len(key) == 1
    return sum(1 for v in members if v.profile and (
        v.profile.primary == key[0] or (cat and category_of(v.profile.primary) == key[0])))


def _target(prof: Profile, by_key: dict[Key, list[str]]) -> str | None:
    """The existing folder keyed by the video's primary subject (a two-part one first)."""
    found: list[str] = []
    for s in prof.others():
        found += by_key.get((prof.primary, s), [])
    found += by_key.get((prof.primary,), [])
    return found[0] if found else None


def _assign(vids: list[Vid], label: dict[int, str], forced: dict[str, Key], p: Params,
            taken: set[str], plan: Plan) -> None:
    """The assignment rounds (module docstring, step 3); changes `label` in place."""
    movable = [v for v in vids if not v.fixed]
    for _ in range(MAX_ROUNDS):
        by_folder = _members(vids, label)
        keys = derive_keys(by_folder, forced)
        for f in [f for f in keys if f not in forced]:
            m = by_folder[f]
            if len(m) < p.min_size and not any(v.locked for v in m) and not _named_for(f, keys[f]):
                del keys[f]                         # a small leftover folder of no clear subject
        strength = {f: _strength(by_folder[f], k) for f, k in keys.items()}
        by_key: dict[Key, list[str]] = {}
        for f, k in keys.items():
            by_key.setdefault(k, []).append(f)
        for folders in by_key.values():             # the first folder of a key is the one that stays
            folders.sort(key=lambda f: (-strength[f], f))
        new = dict(label)
        pool: dict[str, list[Vid]] = {}
        peers = Counter(v.profile.primary for v in movable)
        for v in movable:
            cur = label[v.id]
            prim = v.profile.primary
            # a category folder only keeps a video whose own subject has no folder and too few peers
            alone = (prim,) not in by_key and peers[prim] < p.min_size
            if cur and cur in keys and _fits(keys[cur], v.profile, alone):
                canonical = by_key[keys[cur]][0]    # folders with the same key merge into one
                if canonical != cur:
                    new[v.id] = canonical
                continue
            target = _target(v.profile, by_key)
            if target is not None:
                new[v.id] = target
            else:
                pool.setdefault(v.profile.primary, []).append(v)
        placed: set[int] = set()
        for subject in sorted(pool, key=lambda s: pool[s][0].id):
            members = pool[subject]
            base = sanitize_folder_name(subject)
            if len(members) < p.min_size or not base:
                continue
            name = unique_folder_name(base, taken)
            taken.add(name.casefold())
            forced[name] = (subject,)
            plan.created[name] = ("new", None)
            by_key[(subject,)] = [name]
            for v in members:
                new[v.id] = name
                placed.add(v.id)
        fallback: dict[str, list[Vid]] = {}         # category -> videos without a folder so far
        leftover: list[Vid] = []
        for members in pool.values():
            for v in members:
                if v.id in placed:
                    continue
                other = next((by_key[(s,)][0] for s in v.profile.others() if (s,) in by_key), "")
                cat = category_of(v.profile.primary)
                if not other and cat and (cat,) in by_key:
                    other = by_key[(cat,)][0]
                elif not other and cat:
                    fallback.setdefault(cat, []).append(v)
                new[v.id] = other
                if not other:
                    leftover.append(v)
        for cat in sorted(fallback, key=lambda c: fallback[c][0].id):
            members = fallback[cat]
            base = sanitize_folder_name(cat)
            if len(members) < p.min_size or not base:
                continue
            name = unique_folder_name(base, taken)
            taken.add(name.casefold())
            forced[name] = (cat,)
            plan.created[name] = ("new", None)
            by_key[(cat,)] = [name]
            for v in members:
                new[v.id] = name
        for v in leftover:                          # last resort: any folder keyed by a counting subject,
            if new[v.id] == "":                     # a generic one too ("man, hat" can sit in "man")
                top = v.profile.weights[v.profile.primary]
                rest = sorted((s for s in v.profile.weights if s != v.profile.primary
                               and v.profile.weights[s] >= DECENT * top),
                              key=lambda s: (-round(v.profile.weights[s], 9), s))
                new[v.id] = next((by_key[(s,)][0] for s in rest if (s,) in by_key), "")
        if new == label:
            return
        label.update(new)


def _split_big(vids: list[Vid], label: dict[int, str], forced: dict[str, Key], p: Params,
               taken: set[str], plan: Plan) -> None:
    """Split every one-part folder above `p.max_size` by its members' most common secondary
    subject (module docstring, step 4)."""
    keys = derive_keys(_members(vids, label), forced)
    for folder in sorted(f for f, k in keys.items() if len(k) == 1):
        main = keys[folder][0]
        while True:
            members = [v for v in vids if label[v.id] == folder]
            if len(members) <= p.max_size:
                break
            counts = Counter(s for v in members if not v.fixed
                             for s in v.profile.weights if s != main and v.profile.has(s))
            chosen = None
            for s in sorted(counts, key=lambda s: (-counts[s], s)):
                movers = [v for v in members if not v.fixed and v.profile.has(s) and s != main]
                if len(movers) >= p.min_size and len(members) - len(movers) >= p.min_size:
                    chosen = (s, movers)
                    break
            base = sanitize_folder_name(f"{main} {chosen[0]}") if chosen else ""
            if not base:
                break
            name = unique_folder_name(base, taken)
            taken.add(name.casefold())
            forced[name] = (main, chosen[0])
            plan.created[name] = ("split", folder)
            for v in chosen[1]:
                label[v.id] = name


def follow_near_dups(vids: list[Vid], label: dict[int, str], pairs: list[tuple[int, int]],
                     plan: Plan) -> None:
    """Put the videos of every near-duplicate chain into one folder (module docstring, step 5)."""
    by_id = {v.id: v for v in vids}
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        if a in by_id and b in by_id:
            parent[find(max(a, b))] = find(min(a, b))
    comps: dict[int, list[int]] = {}
    for x in list(parent):
        comps.setdefault(find(x), []).append(x)
    for root in sorted(comps):
        ids = sorted(comps[root])
        if len(ids) < 2:
            continue
        anchors = [i for i in ids if by_id[i].fixed] or ids
        folder = next((label[i] for i in anchors if label[i]), label[anchors[0]])
        for i in ids:
            if not by_id[i].fixed and label[i] != folder:
                label[i] = folder
                plan.near_dup_moved.add(i)


def plan_groups(vids: list[Vid], p: Params, taken: set[str],
                near_dups: list[tuple[int, int]] = ()) -> Plan:
    """The final folder of every video. `taken` holds the lower-case names that new folders
    must not use (existing folders, the unsorted folder); it is extended with the new names."""
    label = {v.id: v.group for v in vids}
    plan = Plan(label)
    forced: dict[str, Key] = {}
    _assign(vids, label, forced, p, taken, plan)
    _split_big(vids, label, forced, p, taken, plan)
    follow_near_dups(vids, label, list(near_dups), plan)
    return plan


def plan_renames(vids: list[Vid], taken: set[str]) -> list[tuple[str, str]]:
    """`(old, new)` folder names: existing folders with a clear key, no locked member, and a
    name that is not the key's yet (module docstring, "Before planning")."""
    by_folder = _members(vids, {v.id: v.group for v in vids})
    keys = derive_keys(by_folder, {})
    found = []
    for folder, key in keys.items():
        counts = Counter(v.profile.primary for v in by_folder[folder] if v.profile)
        found.append((-counts[key[0]], folder, key))
    out = []
    seen: set[Key] = set()
    for neg_n, folder, key in sorted(found):
        if key in seen:
            continue                    # a folder with the same key merges into the first one
        seen.add(key)
        n = -neg_n
        if (len(key) != 1 or any(v.locked for v in by_folder[folder]) or n < RENAME_MIN
                or _named_for(folder, key)):
            continue
        base = sanitize_folder_name(key[0])
        if not base:
            continue
        name = unique_folder_name(base, taken)
        taken.add(name.casefold())
        out.append((folder, name))
    return out


# --------------------------------------------------------------------------- run

@dataclass
class GroupsResult:
    job_id: int | None = None
    enabled: bool = True
    dry_run: bool = False
    videos: int = 0            # videos looked at (searchable originals in a library folder)
    groups: int = 0            # group folders before this run
    moved: int = 0             # files moved (originals and copies)
    to_unsorted: int = 0       # ... of which to the unsorted folder
    new_groups: int = 0
    splits: int = 0
    renamed: int = 0           # folders renamed to their subject
    copies_moved: int = 0      # exact-duplicate copies that followed their original
    near_dup_moved: int = 0    # videos moved to sit with their near-duplicate
    failed: int = 0            # moves and renames that failed (retried next run)
    removed_folders: int = 0
    seconds: float = 0.0
    stopped: str | None = None
    failures: list[str] = field(default_factory=list)
    moves: list[dict] = field(default_factory=list)
    new_group_list: list[dict] = field(default_factory=list)
    split_list: list[dict] = field(default_factory=list)
    rename_list: list[dict] = field(default_factory=list)
    removed_list: list[str] = field(default_factory=list)

    _LISTS = ("job_id", "stopped", "failures", "moves", "new_group_list", "split_list",
              "rename_list", "removed_list", "dry_run", "enabled")

    def counts(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k not in self._LISTS}

    def report(self) -> dict:
        return {"moves": list(self.moves), "new_groups": list(self.new_group_list),
                "splits": list(self.split_list), "renames": list(self.rename_list),
                "removed_folders": list(self.removed_list),
                "failed": list(self.failures), "dry_run": self.dry_run}


def _taken_names(cfg: Config, existing: set[str]) -> set[str]:
    taken = {n.casefold() for n in existing} | {cfg.groups.unsorted_folder.casefold()}
    try:
        taken |= {e.name.casefold() for e in os.scandir(cfg.folders.library)}
    except OSError:
        pass
    return taken


def _move_file(cfg: Config, con: sqlite3.Connection, video_id: int, src: str, dst_folder: str,
               reason: str) -> str:
    """Move one library file into `<library>/<dst_folder>` and record it; returns the new path.
    The database changes only after the file moved (and the file goes back if that fails)."""
    source = Path(src)
    if not source.is_file():
        raise FileNotFoundError(src)
    from_folder = top_folder(cfg, src)
    dest = move_unique(source, cfg.folders.library / dst_folder)
    try:
        con.execute("BEGIN")
        con.execute("UPDATE videos SET path=? WHERE id=?", (str(dest), video_id))
        con.execute("INSERT INTO group_moves(video_id, from_folder, to_folder, reason) "
                    "VALUES (?, ?, ?, ?)", (video_id, from_folder, dst_folder, reason))
        con.execute("COMMIT")
    except BaseException:
        if con.in_transaction:
            con.execute("ROLLBACK")
        try:
            os.rename(dest, source)
        except OSError:
            log.error("could not put %s back after a failed database update", dest)
        raise
    return str(dest)


def _remove_if_empty(cfg: Config, name: str) -> bool:
    """`os.rmdir` of `<library>/<name>`: only a direct child of the library, never the unsorted
    folder, and the operating system refuses when anything is inside."""
    if not name or name.casefold() == cfg.groups.unsorted_folder.casefold():
        return False
    path = cfg.folders.library / name
    if path.parent != cfg.folders.library or path.is_symlink() or not path.is_dir():
        return False
    try:
        os.rmdir(path)
    except OSError:
        return False
    return True


def _unsorted_target(cfg: Config, group: str) -> str:
    return group or cfg.groups.unsorted_folder


def _load(cfg: Config, con: sqlite3.Connection) -> tuple[dict[int, str], list[Vid]]:
    """Paths and planner records of the searchable originals that sit in a library folder."""
    info = {r["id"]: r for r in con.execute(
        "SELECT id, path, group_locked FROM videos WHERE status='done' AND duplicate_of IS NULL "
        "AND missing=0 ORDER BY id")}
    clips: dict[int, list[tuple[float | None, list[str]]]] = {}
    for r in con.execute(
            "SELECT c.video_id, c.start_s, c.end_s, c.subjects FROM clips c "
            "JOIN videos v ON v.id = c.video_id "
            "WHERE v.status='done' AND v.duplicate_of IS NULL AND v.missing=0 "
            "ORDER BY c.video_id, c.idx"):
        subs = split_subjects(r["subjects"])
        if subs:
            dur = (r["end_s"] - r["start_s"]) if r["start_s"] is not None and r["end_s"] is not None else None
            clips.setdefault(r["video_id"], []).append((dur, subs))
    paths: dict[int, str] = {}
    vids: list[Vid] = []
    for vid, r in info.items():
        g = group_of(cfg, r["path"])
        if g is None:
            continue
        paths[vid] = r["path"]
        vids.append(Vid(vid, g, bool(r["group_locked"]) and g != "", build_profile(clips.get(vid, []))))
    return paths, vids


def _rename_folder(cfg: Config, con: sqlite3.Connection, old: str, new: str) -> int:
    """Rename `<library>/<old>` to `<new>` and update every path inside in one transaction;
    returns the number of database rows changed. The folder goes back if the database fails."""
    lib = cfg.folders.library
    src, dst = lib / old, lib / new
    if src.parent != lib or src.is_symlink() or not src.is_dir() or dst.exists():
        raise FileExistsError(new)
    prefix = str(src) + os.sep
    rows = [(r["id"], r["path"]) for r in con.execute("SELECT id, path FROM videos")
            if r["path"].startswith(prefix)]
    os.rename(src, dst)                     # fails (and changes nothing) when a file in it is open
    try:
        con.execute("BEGIN")
        for vid, path in rows:
            con.execute("UPDATE videos SET path=? WHERE id=?", (str(dst) + os.sep + path[len(prefix):], vid))
            con.execute("INSERT INTO group_moves(video_id, from_folder, to_folder, reason) "
                        "VALUES (?, ?, ?, 'renamed')", (vid, old, new))
        con.execute("COMMIT")
    except BaseException:
        if con.in_transaction:
            con.execute("ROLLBACK")
        try:
            os.rename(dst, src)
        except OSError:
            log.error("could not rename %s back after a failed database update", dst)
        raise
    return len(rows)


def update(cfg: Config, con: sqlite3.Connection, *, dry_run: bool = False,
           progress: Callable[[dict], None] | None = None) -> GroupsResult:
    """Plan and (unless `dry_run`) carry out one regroup pass. No job record; see `run`."""
    started = time.monotonic()
    progress = progress or (lambda ev: None)
    result = GroupsResult(enabled=cfg.groups.enabled, dry_run=dry_run)
    if not cfg.groups.enabled:
        return result

    progress({"stage": "plan", "done": 0, "total": 0, "file": None})
    paths, vids = _load(cfg, con)
    result.videos = len(vids)
    result.groups = len({v.group for v in vids if v.group})

    # renames first: a renamed folder then simply is the key folder in the plan
    renames = plan_renames(vids, _taken_names(cfg, {v.group for v in vids if v.group}))
    if renames:
        done: list[tuple[str, str]] = []
        for old, new in renames:
            members = sum(1 for v in vids if v.group == old)
            if dry_run:
                done.append((old, new))
            else:
                try:
                    _rename_folder(cfg, con, old, new)
                    done.append((old, new))
                except Exception as e:
                    log.warning("could not rename %s to %s: %s: %s", old, new, type(e).__name__, e)
                    result.failed += 1
                    result.failures.append(f"rename {old}: {type(e).__name__}")
                    continue
                log.info("renamed folder %s -> %s", old, new)
            result.rename_list.append({"from": old, "to": new, "size": members})
        result.renamed = len(done)
        if done and not dry_run:
            paths, vids = _load(cfg, con)
        elif done:
            mapping = dict(done)
            vids = [Vid(v.id, mapping.get(v.group, v.group), v.locked, v.profile) for v in vids]
            for vid, path in list(paths.items()):
                top = top_folder(cfg, path)
                if top in mapping:
                    paths[vid] = str(cfg.folders.library / mapping[top] / Path(path).relative_to(
                        cfg.folders.library / top))

    current = {v.id: v.group for v in vids}
    taken = _taken_names(cfg, {g for g in current.values() if g})
    pairs = [(r[0], r[1]) for r in con.execute(
        "SELECT video_a, video_b FROM near_duplicates WHERE status IN ('flagged', 'dismissed')")]
    plan = plan_groups(vids, Params.of(cfg), taken, pairs)
    final = plan.labels
    ids = [v.id for v in vids]

    moves = [(vid, current[vid], final[vid]) for vid in ids if current[vid] != final[vid]]
    for name, (kind, origin) in plan.created.items():
        size = sum(1 for g in final.values() if g == name)
        if not size:
            continue
        if kind == "new":
            result.new_group_list.append({"name": name, "size": size})
        else:
            result.split_list.append({"from": origin, "to": name, "size": size})
    result.new_groups = len(result.new_group_list)
    result.splits = len(result.split_list)

    reasons = {}
    for vid, cur, new in moves:
        if vid in plan.near_dup_moved:
            reasons[vid] = "near duplicate"
        elif new in plan.created:
            reasons[vid] = "split" if plan.created[new][0] == "split" else "new group"
        elif new == "":
            reasons[vid] = "no longer fits"
        else:
            reasons[vid] = "assigned" if cur == "" else "better fit"

    sources: set[str] = set()
    dest_group = dict(current)                              # where each original is (or will be)
    for n, (vid, cur, new) in enumerate(moves):
        target = _unsorted_target(cfg, new)
        file_name = Path(paths[vid]).name
        progress({"stage": "move", "done": n, "total": len(moves), "file": file_name})
        entry = {"video_id": vid, "file": file_name, "from": top_folder(cfg, paths[vid]),
                 "to": target, "reason": reasons[vid]}
        if dry_run:
            entry["path"] = str(cfg.folders.library / target / file_name)
            result.moves.append(entry)
            dest_group[vid] = new
            continue
        try:
            entry["path"] = _move_file(cfg, con, vid, paths[vid], target, reasons[vid])
        except Exception as e:
            log.warning("could not move %s to %s: %s: %s", paths[vid], target, type(e).__name__, e)
            result.failed += 1
            result.failures.append(f"{file_name}: {type(e).__name__}")
            continue
        paths[vid] = entry["path"]
        dest_group[vid] = new
        result.moves.append(entry)
        result.moved += 1
        if new == "":
            result.to_unsorted += 1
        if cur:
            sources.add(cur)
        log.info("grouped %s: %s -> %s (%s)", file_name, entry["from"] or "library", target,
                 reasons[vid])
    if dry_run:
        result.moved = len(result.moves)
        result.to_unsorted = sum(1 for m in result.moves if m["to"] == cfg.groups.unsorted_folder)
    result.near_dup_moved = sum(1 for m in result.moves if m["reason"] == "near duplicate")

    _follow_copies(cfg, con, ids, paths, dest_group, result, sources, dry_run)

    if not dry_run:
        for name in sorted(sources):
            if _remove_if_empty(cfg, name):
                result.removed_folders += 1
                result.removed_list.append(name)
    result.seconds = round(time.monotonic() - started, 2)
    progress({"stage": "done", "done": 1, "total": 1, "file": None})
    return result


def _follow_copies(cfg: Config, con: sqlite3.Connection, ids: list[int], paths: dict[int, str],
                   dest_group: dict[int, str], result: GroupsResult, sources: set[str],
                   dry_run: bool) -> None:
    """Move exact-duplicate copies into the folder their original is in (a copy the user put in
    a group folder himself is locked and stays)."""
    known = set(ids)
    copies = con.execute(
        "SELECT id, path, duplicate_of, group_locked FROM videos WHERE status='duplicate' "
        "AND missing=0 AND duplicate_of IS NOT NULL ORDER BY id").fetchall()
    for c in copies:
        orig = c["duplicate_of"]
        if orig not in known:
            continue
        have = group_of(cfg, c["path"])
        want = dest_group[orig]
        if have is None or c["group_locked"] and have != "" or have == want:
            continue
        target = _unsorted_target(cfg, want)
        file_name = Path(c["path"]).name
        entry = {"video_id": c["id"], "file": file_name, "from": top_folder(cfg, c["path"]),
                 "to": target, "reason": "follows original"}
        if dry_run:
            entry["path"] = str(cfg.folders.library / target / file_name)
            result.moves.append(entry)
            result.moved += 1
            result.copies_moved += 1
            continue
        try:
            entry["path"] = _move_file(cfg, con, c["id"], c["path"], target, "follows original")
        except Exception as e:
            log.warning("could not move the copy %s: %s: %s", c["path"], type(e).__name__, e)
            result.failed += 1
            result.failures.append(f"{file_name}: {type(e).__name__}")
            continue
        result.moves.append(entry)
        result.moved += 1
        result.copies_moved += 1
        if have:
            sources.add(have)


def run(cfg: Config, con: sqlite3.Connection, *, dry_run: bool = False,
        progress: Callable[[dict], None] | None = None) -> GroupsResult:
    """`update` with a job record (CLI and service); a dry run leaves no record."""
    if dry_run or not cfg.groups.enabled:
        return update(cfg, con, dry_run=dry_run, progress=progress)
    job_id = con.execute("INSERT INTO jobs(kind) VALUES ('regroup')").lastrowid
    status, error = "failed", None
    result = GroupsResult(job_id)
    try:
        result = update(cfg, con, progress=progress)
        result.job_id = job_id
        status = "done"
    except BaseException as e:
        status, error = ("stopped" if isinstance(e, KeyboardInterrupt) else "failed"), repr(e)
        raise
    finally:
        if con.in_transaction:
            con.execute("ROLLBACK")
        con.execute(
            "UPDATE jobs SET finished_at=strftime('%Y-%m-%dT%H:%M:%fZ', 'now'), status=?, "
            "counts=?, error=? WHERE id=?", (status, json.dumps(result.counts()), error, job_id))
    return result


def update_quietly(cfg: Config, con: sqlite3.Connection) -> GroupsResult | None:
    """The automatic step after an ingest, upgrade or rescan: never raises (a failure is logged)."""
    if not cfg.groups.enabled:
        return None
    try:
        return update(cfg, con)
    except Exception:
        log.exception("regrouping failed")
        if con.in_transaction:
            con.execute("ROLLBACK")
        return None
