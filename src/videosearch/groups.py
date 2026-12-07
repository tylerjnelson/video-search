"""Automatic grouping of library videos into subfolders.

The folder is the group: a video's group is the first path component under the library folder.
Files directly in the library folder, or in the unsorted folder (`[groups] unsorted_folder`),
are "unsorted". Each regroup run does this, with nothing for the user to approve:

1. Every group gets a centroid, the normalised mean of its members' video vectors (a video vector
   is the normalised mean of its clip vectors, as in `neardup`). Locked members count too.
2. An unlocked video in a group moves to another group when that group's centroid is at least
   `assign_threshold` away (cosine) and beats the current group by `move_margin` (the video's own
   group is measured without the video itself). If its own group no longer fits it (below
   `assign_threshold - move_margin`, the group has at least `min_group_size` members) and no other
   group qualifies, it goes to the unsorted folder. The rule is deliberately conservative.
3. An unsorted video joins the best group when that is at least `assign_threshold`.
4. The remaining unsorted videos are clustered (average-linkage agglomerative clustering on
   cosine; merging stops below `cluster_threshold`; a merge never makes a cluster bigger than
   `max_group_size`). Each cluster of at least `min_group_size` videos becomes a new group folder.
   The pool is limited to `POOL_CAP` items for the O(n^2) matrix: a bigger pool (the first run on
   an existing flat library) is first reduced by leader clustering (a video joins the first
   leader within a high cosine, else becomes one; the threshold is raised until the leaders
   fit), and the leaders are then merged. Whatever does not fit stays unsorted for the next run.
5. A group above `max_group_size` is split in two (2-means over the member vectors, several
   deterministic restarts); the half holding the locked members (or the bigger one) keeps the
   folder, the other half gets a new folder. Locked members never move.

Steps 2 to 4 repeat in memory (at most `MAX_ROUNDS` times) until nothing changes, then the files
move, so a second run on unchanged data plans no moves. The result is deterministic (videos are
processed in id order).

A new group is named from its members' text (captions, translations or English speech, on-screen
text): the 1 to 4 words that are most frequent in the group and rarest in the whole library
(TF-IDF); the name is made safe for Windows and unique among the library's folders. Fallback:
"group N".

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
import math
import os
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import neardup
from .config import FAILED_DIRNAME, Config
from .fsutil import move_unique

log = logging.getLogger(__name__)

MAX_ROUNDS = 4       # in-memory regrouping rounds per run
POOL_CAP = 1500      # most items in the clustering matrix
BLOCK = 2048         # videos per block of the assignment matrix product
MAX_NAME = 40        # characters of a folder name
NEW = "\0new:"       # prefix of the temporary label of a group that is not named yet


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


# --------------------------------------------------------------------------- naming from text

STOPWORDS = frozenset("""
a about above across after again against all also although always am an and any are around as at
away back be because been before being below between both but by came can cannot come could did
do does doing done down during each even every few for from further get gets getting give go goes
going got had has have having he her here hers herself him himself his how however i if in into
is it its itself just keep know like made make many may me might more most much must my myself
near never next no nor not now of off often on once one only onto or other others our ours out
over own per put quite rather really same say says see seem seems she should show shows shown
since so some something still such take than that the their theirs them themselves then there
these they thing things this those though through thus to too toward towards under until up upon
us use used uses using very want was way we well were what when where whether which while who
whom whose why will with within without would yet you your yours yourself
video videos clip clips image images frame frames scene scenes shot shots footage appears appear
appearing seen seems looking looks look visible background foreground camera view picture screen
text caption captions speech speaker speaking says said saying audio sound music description
english translation language people person man woman men women left right top bottom front side
middle different another together while another first second third new old big small little
""".split())

_TOKEN = re.compile(r"\b[^\W\d_]{3,}\b")


def _tokens(text: str) -> set[str]:
    out = set()
    for t in _TOKEN.findall(text.lower()):
        if t in STOPWORDS:
            continue
        if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]                              # dogs -> dog (good enough for a folder name)
        if t not in STOPWORDS:
            out.add(t)
    return out


def video_terms(con: sqlite3.Connection) -> dict[int, set[str]]:
    """Distinct words of each searchable original's captions, English text (the translation, or
    the speech when it is English) and on-screen text."""
    out: dict[int, set[str]] = {}
    for r in con.execute(
            "SELECT c.video_id, c.caption, c.transcript, c.translation, c.ocr_text, v.speech_lang "
            "FROM clips c JOIN videos v ON v.id = c.video_id "
            "WHERE v.status='done' AND v.duplicate_of IS NULL"):
        parts = [r["caption"], r["ocr_text"], r["translation"]]
        if not r["translation"] and (r["speech_lang"] or "en") == "en":
            parts.append(r["transcript"])
        out.setdefault(r["video_id"], set()).update(_tokens(" ".join(p for p in parts if p)))
    return out


def distinctive_words(members: list[int], terms: dict[int, set[str]], *, contrast: list[int] | None = None,
                      limit: int = 4) -> list[str]:
    """The 1 to `limit` words most typical of `members` and rarest in the library (TF-IDF over
    videos: share of members that have the word times its inverse document frequency). With
    `contrast` (the other half of a split group) words common there are discounted."""
    n_lib = max(len(terms), 1)
    df: dict[str, int] = {}
    for words in terms.values():
        for w in words:
            df[w] = df.get(w, 0) + 1
    have: dict[str, int] = {}
    for v in members:
        for w in terms.get(v, ()):
            have[w] = have.get(w, 0) + 1
    other: dict[str, int] = {}
    for v in contrast or ():
        for w in terms.get(v, ()):
            other[w] = other.get(w, 0) + 1
    n = max(len(members), 1)
    need = 2 if len(members) >= 3 else 1
    scored = []
    for w, m in have.items():
        if m < need or m / n < 0.3:
            continue
        score = (m / n) * (math.log((n_lib + 1) / (df[w] + 1)) + 1.0)
        if contrast:
            score *= 1.0 - 0.8 * other.get(w, 0) / len(contrast)
        scored.append((-score, w))
    scored.sort()
    if not scored:
        return []
    top = -scored[0][0]
    words = [w for s, w in scored if -s >= 0.35 * top][:limit]
    if len(words) == limit and -scored[limit - 1][0] < 0.9 * -scored[limit - 2][0]:
        words = words[:limit - 1]
    return words[:limit]


# --------------------------------------------------------------------------- planning

@dataclass(frozen=True)
class Params:
    assign: float
    margin: float
    cluster: float
    min_size: int
    max_size: int

    @classmethod
    def of(cls, cfg: Config) -> "Params":
        g = cfg.groups
        return cls(g.assign_threshold, g.move_margin, g.cluster_threshold,
                   g.min_group_size, g.max_group_size)


@dataclass
class Plan:
    labels: list[str]                                   # final group per video ("" unsorted)
    new_groups: dict[str, list[int]] = field(default_factory=dict)   # temporary label -> row indices
    split_from: dict[str, str] = field(default_factory=dict)         # temporary label -> group it came from


def _assign_rounds(V: np.ndarray, label: list[str], lock: np.ndarray, p: Params) -> None:
    """Move unlocked videos between the existing groups, to unsorted or in from unsorted,
    changing `label` in place (see the module docstring, steps 2 and 3)."""
    n, dims = V.shape
    for _ in range(MAX_ROUNDS):
        names = sorted({g for g in label if g})
        if not names:
            return
        index = {g: i for i, g in enumerate(names)}
        lab = np.array([index.get(g, -1) for g in label])
        sums = np.zeros((len(names), dims), np.float32)
        for i in range(len(names)):
            sums[i] = V[lab == i].sum(axis=0)
        counts = np.bincount(lab[lab >= 0], minlength=len(names))
        norms = np.maximum(np.linalg.norm(sums, axis=1), 1e-9)
        new = list(label)
        for s in range(0, n, BLOCK):
            dots = V[s:s + BLOCK] @ sums.T
            cos = dots / norms
            for r in range(len(dots)):
                i = s + r
                if lock[i]:
                    continue
                g = int(lab[i])
                row = cos[r].copy()
                own = None
                if g >= 0:
                    if counts[g] > 1:   # the group without this video
                        rest = math.sqrt(max(float(norms[g]) ** 2 - 2.0 * float(dots[r, g]) + 1.0, 1e-12))
                        own = (float(dots[r, g]) - 1.0) / rest
                    row[g] = -np.inf
                j = int(row.argmax())
                best = float(row[j])
                if g < 0:
                    if best >= p.assign:
                        new[i] = names[j]
                elif best >= p.assign:
                    allowed = not (counts[g] == 1 and counts[j] < 2)
                    if allowed and (own is None or best - own >= p.margin):
                        new[i] = names[j]
                elif own is not None and counts[g] >= p.min_size and own < p.assign - p.margin:
                    new[i] = ""
        changed = new != label
        label[:] = new
        if not changed:
            return


def _leaders(V: np.ndarray, threshold: float, cap: int) -> tuple[list[int], list[list[int]]]:
    """Leader clustering: the first video, and each video not within `threshold` (cosine) of an
    earlier leader, becomes a leader; the others join their nearest leader. Raises the threshold
    until there are at most `cap` leaders (past 0.995 the later leaders are dropped, their members
    with them: they stay unsorted for the next run)."""
    t = threshold
    while True:
        lead = np.zeros((min(len(V), cap * 2) + 1, V.shape[1]), np.float32)
        members: list[list[int]] = []
        m = 0
        for i in range(len(V)):
            if m:
                sims = lead[:m] @ V[i]
                j = int(sims.argmax())
                if sims[j] >= t:
                    members[j].append(i)
                    continue
            if m >= cap and t >= 0.995:
                continue
            if m >= cap:
                break                                  # too many at this threshold: raise it
            lead[m] = V[i]
            members.append([i])
            m += 1
        else:
            return [mem[0] for mem in members], members
        t = min(0.995, t + 0.02)


def cluster_vectors(V: np.ndarray, p: Params) -> list[list[int]]:
    """Average-linkage agglomerative clustering of unit vectors (rows) by cosine. Returns the
    clusters (lists of row indices, sorted) with at least `p.min_size` rows."""
    n = len(V)
    if n < p.min_size:
        return []
    if n > POOL_CAP:
        _, groups = _leaders(V, min(0.97, p.cluster + 0.10), POOL_CAP)
    else:
        groups = [[i] for i in range(n)]
    k = len(groups)
    w = np.array([len(g) for g in groups], dtype=np.float64)
    sums = np.stack([V[g].sum(axis=0) for g in groups]).astype(np.float32)
    # average pairwise cosine of two clusters of unit vectors = (sum . sum) / (n_a n_b)
    S = (sums @ sums.T) / (w[:, None] * w[None, :]).astype(np.float32)
    np.fill_diagonal(S, -np.inf)
    members = [list(g) for g in groups]
    while k > 1:
        flat = int(S.argmax())
        a, b = divmod(flat, S.shape[0])
        if not S[a, b] >= p.cluster:
            break
        if w[a] + w[b] > p.max_size:
            S[a, b] = S[b, a] = -np.inf
            continue
        row = ((w[a] * S[a] + w[b] * S[b]) / (w[a] + w[b])).astype(np.float32)
        S[a, :] = row
        S[:, a] = row
        S[a, a] = -np.inf
        S[b, :] = -np.inf
        S[:, b] = -np.inf
        w[a] += w[b]
        w[b] = 0
        members[a] += members[b]
        members[b] = []
        k -= 1
    out = [sorted(m) for m in members if len(m) >= p.min_size]
    out.sort(key=lambda m: m[0])
    return out


def split_two(V: np.ndarray, restarts: int = 4) -> np.ndarray:
    """2-means on unit vectors (cosine): a boolean array, True for the second cluster. Seeds are
    chosen deterministically (an evenly spaced member and the member farthest from it); the
    restart with the best total cosine to its centroids wins."""
    n = len(V)
    best, best_score = None, -np.inf
    for r in range(restarts):
        a = (n * r) // restarts
        b = int((V @ V[a]).argmin())
        if b == a:
            continue
        cents = np.stack([V[a], V[b]])
        lab = None
        for _ in range(25):
            sims = V @ cents.T
            new = sims.argmax(axis=1)
            if lab is not None and np.array_equal(new, lab):
                break
            lab = new
            for c in (0, 1):
                if (lab == c).any():
                    s = V[lab == c].sum(axis=0)
                    cents[c] = s / max(float(np.linalg.norm(s)), 1e-9)
        score = float(np.take_along_axis(V @ cents.T, lab[:, None], axis=1).sum())
        if (lab == 0).any() and (lab == 1).any() and score > best_score:
            best, best_score = lab == 1, score
    return best if best is not None else np.zeros(n, bool)


def _split_big(V: np.ndarray, label: list[str], lock: np.ndarray, p: Params, plan: Plan) -> None:
    """Split every group above `p.max_size` in two (repeatedly while a part is still too big)."""
    counter = max((int(g[len(NEW):]) for g in label if g.startswith(NEW)), default=0)
    work = sorted({g for g in label if g})
    guard = 0
    while work and guard < 1000:
        guard += 1
        g = work.pop(0)
        idx = [i for i, x in enumerate(label) if x == g]
        if len(idx) <= p.max_size:
            continue
        flag = split_two(V[idx])
        locked_in = [int(sum(1 for k, i in enumerate(idx) if flag[k] == side and lock[i]))
                     for side in (False, True)]
        sizes = [int((flag == side).sum()) for side in (False, True)]
        # the half with the locked videos (else the bigger one, else the one with the lowest row)
        keep = max((False, True), key=lambda s: (locked_in[int(s)], sizes[int(s)], s is False))
        moving = [i for k, i in enumerate(idx) if flag[k] != keep and not lock[i]]
        if len(moving) < p.min_size:
            continue
        counter += 1
        token = f"{NEW}{counter}"
        for i in moving:
            label[i] = token
        plan.split_from[token] = g
        work += [g, token]


def plan_groups(V: np.ndarray, current: list[str], locked: list[bool], p: Params) -> Plan:
    """The final group of every video (rows of `V`, unit vectors; `current` is the group now,
    "" for unsorted). New groups carry temporary labels `NEW + number`; `Plan.new_groups`
    lists their rows."""
    label = list(current)
    lock = np.array(locked, dtype=bool)
    plan = Plan(label)
    counter = 0
    if len(label):
        for _ in range(3):
            _assign_rounds(V, label, lock, p)
            pool = [i for i, g in enumerate(label) if g == "" and not lock[i]]
            clusters = cluster_vectors(V[pool], p) if pool else []
            if not clusters:
                break
            for c in clusters:
                counter += 1
                for k in c:
                    label[pool[k]] = f"{NEW}{counter}"
        # a new group the assignment rounds drained below the minimum is dissolved
        sizes: dict[str, int] = {}
        for g in label:
            sizes[g] = sizes.get(g, 0) + 1
        for i, g in enumerate(label):
            if g.startswith(NEW) and sizes[g] < p.min_size:
                label[i] = ""
        _split_big(V, label, lock, p, plan)
    for i, g in enumerate(label):
        if g.startswith(NEW):
            plan.new_groups.setdefault(g, []).append(i)
    plan.split_from = {t: g for t, g in plan.split_from.items() if t in plan.new_groups}
    return plan


# --------------------------------------------------------------------------- run

@dataclass
class GroupsResult:
    job_id: int | None = None
    enabled: bool = True
    dry_run: bool = False
    videos: int = 0            # videos looked at (searchable, with vectors, in a library folder)
    groups: int = 0            # group folders before this run
    moved: int = 0             # files moved (originals and copies)
    to_unsorted: int = 0       # ... of which to the unsorted folder
    new_groups: int = 0
    splits: int = 0
    copies_moved: int = 0      # exact-duplicate copies that followed their original
    failed: int = 0            # moves that failed (retried next run)
    removed_folders: int = 0
    seconds: float = 0.0
    stopped: str | None = None
    failures: list[str] = field(default_factory=list)
    moves: list[dict] = field(default_factory=list)
    new_group_list: list[dict] = field(default_factory=list)
    split_list: list[dict] = field(default_factory=list)
    removed_list: list[str] = field(default_factory=list)

    _LISTS = ("job_id", "stopped", "failures", "moves", "new_group_list", "split_list",
              "removed_list", "dry_run", "enabled")

    def counts(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k not in self._LISTS}

    def report(self) -> dict:
        return {"moves": list(self.moves), "new_groups": list(self.new_group_list),
                "splits": list(self.split_list), "removed_folders": list(self.removed_list),
                "failed": list(self.failures), "dry_run": self.dry_run}


def _taken_names(cfg: Config, existing: set[str]) -> set[str]:
    taken = {n.casefold() for n in existing} | {cfg.groups.unsorted_folder.casefold()}
    try:
        taken |= {e.name.casefold() for e in os.scandir(cfg.folders.library)}
    except OSError:
        pass
    return taken


def _name_new_groups(cfg: Config, con: sqlite3.Connection, plan: Plan, ids: list[int],
                     existing: set[str]) -> dict[str, str]:
    """Folder names for the new groups (temporary label -> name), in order of their first video."""
    if not plan.new_groups:
        return {}
    terms = video_terms(con)
    taken = _taken_names(cfg, existing)
    names: dict[str, str] = {}
    order = sorted(plan.new_groups, key=lambda t: plan.new_groups[t][0])
    members_of = {t: [ids[i] for i in rows] for t, rows in plan.new_groups.items()}
    for token in order:
        contrast = None
        origin = plan.split_from.get(token)
        if origin is not None:
            contrast = [ids[i] for i, g in enumerate(plan.labels) if g == origin]
        words = distinctive_words(members_of[token], terms, contrast=contrast)
        base = sanitize_folder_name(" ".join(words))
        name = unique_folder_name(base, taken) if base else fallback_name(taken)
        taken.add(name.casefold())
        names[token] = name
    return names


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


def update(cfg: Config, con: sqlite3.Connection, *, dry_run: bool = False,
           progress: Callable[[dict], None] | None = None) -> GroupsResult:
    """Plan and (unless `dry_run`) carry out one regroup pass. No job record; see `run`."""
    started = time.monotonic()
    progress = progress or (lambda ev: None)
    result = GroupsResult(enabled=cfg.groups.enabled, dry_run=dry_run)
    if not cfg.groups.enabled:
        return result

    lib = neardup.load_library(con)
    info = {r["id"]: r for r in con.execute(
        "SELECT id, path, group_locked FROM videos WHERE status='done' AND duplicate_of IS NULL "
        "AND missing=0")}
    ids, current, locked, rows = [], [], [], []
    for pos, vid in enumerate(lib.ids):
        r = info.get(vid)
        g = group_of(cfg, r["path"]) if r is not None else None
        if g is None:
            continue
        ids.append(vid)
        rows.append(pos)
        current.append(g)
        locked.append(bool(r["group_locked"]) and g != "")
    result.videos = len(ids)
    result.groups = len({g for g in current if g})
    V = neardup.unit_rows(lib.means[rows].astype(np.float32)) if rows else np.zeros((0, 1), np.float32)

    progress({"stage": "plan", "done": 0, "total": len(ids), "file": None})
    plan = plan_groups(V, current, locked, Params.of(cfg))
    names = _name_new_groups(cfg, con, plan, ids, {g for g in current if g})
    final = [names.get(g, g) for g in plan.labels]

    moves = [(vid, cur, new) for vid, cur, new in zip(ids, current, final) if cur != new]
    for token, name in names.items():
        size = len(plan.new_groups[token])
        origin = plan.split_from.get(token)
        if origin is None:
            result.new_group_list.append({"name": name, "size": size})
        else:
            result.split_list.append({"from": names.get(origin, origin), "to": name, "size": size})
    result.new_groups = len(result.new_group_list)
    result.splits = len(result.split_list)

    token_of = {n: t for t, n in names.items()}
    reasons = {}
    for vid, cur, new in moves:
        if new in token_of:
            reasons[vid] = "split" if token_of[new] in plan.split_from else "new group"
        elif new == "":
            reasons[vid] = "no longer fits"
        else:
            reasons[vid] = "assigned" if cur == "" else "better fit"

    paths = {vid: info[vid]["path"] for vid in ids}
    sources: set[str] = set()
    dest_group = dict(zip(ids, current))                    # where each original is (or will be)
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
