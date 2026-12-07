"""Automatic grouping: planning, moving, locks, naming, the ingest hook, CLI and service."""

import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from videosearch import db, embed, groups
from videosearch.cli import main
from videosearch.config import ConfigError, Groups, ensure_folders, load_config
from videosearch.fsutil import sha256_file
from videosearch.rescan import rescan
from videosearch.search import Searcher
from videosearch.service import create_app
from test_ingest import drop, media  # noqa: F401  (fixtures)
from test_embed import needs_ffmpeg

DIMS = embed.DIMS
RNG = np.random.default_rng(11)
OLD = time.time() - 3600


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


TOPICS = unit(RNG.normal(size=(8, DIMS)))     # nearly orthogonal directions: kinds of video
A, B, C, D = 0, 1, 2, 3


def vec(topic, noise=0.15, mix=None):
    """A vector near topic `topic` (cosine to it about 0.99); `mix` adds another topic's pull."""
    v = TOPICS[topic].copy()
    if mix:
        for t, w in mix.items():
            v = v + w * TOPICS[t]
    return unit(unit(v) + noise * unit(RNG.normal(size=DIMS)))


@pytest.fixture
def cfg(config_file):
    c = load_config(config_file)
    ensure_folders(c)
    return replace(c, groups=Groups(enabled=True, unsorted_folder="_unsorted", assign_threshold=0.5,
                                    move_margin=0.1, cluster_threshold=0.6, min_group_size=3,
                                    max_group_size=6))


@pytest.fixture
def con(cfg):
    con = db.connect(cfg.folders.db_path)
    yield con
    con.close()


_n = [0]


def add(con, cfg, folder, vector, *, name=None, caption=None, locked=0, status="done",
        duplicate_of=None, content=None):
    """An indexed video with a real file in `library/<folder>` and one clip with `vector`."""
    _n[0] += 1
    name = name or f"v{_n[0]}.mp4"
    path = cfg.folders.library / folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content if content is not None else f"video {_n[0]}".encode())
    os.utime(path, (OLD, OLD))
    st = path.stat()
    vid = con.execute(
        "INSERT INTO videos(sha256, path, orig_name, size, mtime, status, duplicate_of, group_locked, "
        "speech_lang) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'en')",
        (sha256_file(path), str(path), name, st.st_size, st.st_mtime, status, duplicate_of,
         locked)).lastrowid
    if status == "done":
        cid = con.execute(
            "INSERT INTO clips(video_id, idx, start_s, end_s, caption) VALUES (?, 0, 0, 10, ?)",
            (vid, caption)).lastrowid
        embed.store_vectors(con, [cid], np.asarray(vector, dtype=np.float32)[None])
    return vid


def folder_of(con, cfg, vid):
    return groups.top_folder(cfg, con.execute("SELECT path FROM videos WHERE id=?", (vid,)).fetchone()[0])


def path_of(con, vid):
    return Path(con.execute("SELECT path FROM videos WHERE id=?", (vid,)).fetchone()[0])


def seed(con, cfg, folder, topic, n=3, **kw):
    return [add(con, cfg, folder, vec(topic), **kw) for _ in range(n)]


def move_log(con):
    return [tuple(r) for r in con.execute(
        "SELECT video_id, from_folder, to_folder, reason FROM group_moves ORDER BY id")]


# ------------------------------------------------------------------ assignment

def test_unsorted_video_joins_the_matching_group(cfg, con):
    seed(con, cfg, "animals", A)
    seed(con, cfg, "cooking", B)
    new = add(con, cfg, "_unsorted", vec(A))
    other = add(con, cfg, "_unsorted", vec(C))
    r = groups.update(cfg, con)
    assert (r.videos, r.groups, r.moved, r.new_groups) == (8, 2, 1, 0)
    assert folder_of(con, cfg, new) == "animals" and (cfg.folders.library / "animals" / path_of(con, new).name).is_file()
    assert folder_of(con, cfg, other) == "_unsorted"
    assert move_log(con) == [(new, "_unsorted", "animals", "assigned")]


def test_a_new_group_needs_the_minimum_size(cfg, con):
    seed(con, cfg, "animals", A)
    two = [add(con, cfg, "_unsorted", vec(B), caption="red kettle on the stove") for _ in range(2)]
    r = groups.update(cfg, con)
    assert r.moved == 0 and r.new_groups == 0
    assert all(folder_of(con, cfg, v) == "_unsorted" for v in two)

    three = two + [add(con, cfg, "", vec(B), caption="red kettle on the stove")]   # library folder itself
    r = groups.update(cfg, con)
    assert (r.new_groups, r.moved) == (1, 3)
    folders = {folder_of(con, cfg, v) for v in three}
    assert len(folders) == 1 and folders != {"_unsorted"} and folders != {""}
    (name,) = folders
    assert (cfg.folders.library / name).is_dir() and name == groups.sanitize_folder_name(name)
    assert "kettle" in name or "stove" in name or "red" in name
    assert {m[3] for m in move_log(con)} == {"new group"}


def test_unrelated_unsorted_videos_do_not_form_a_group(cfg, con):
    vs = [add(con, cfg, "_unsorted", vec(t)) for t in (A, B, C, D)]
    r = groups.update(cfg, con)
    assert r.moved == 0 and r.new_groups == 0


# ------------------------------------------------------------------ moving between groups

def test_move_needs_to_beat_the_current_group_by_the_margin(cfg, con):
    seed(con, cfg, "animals", A)
    seed(con, cfg, "cooking", B)
    near = add(con, cfg, "animals", vec(A, mix={B: 0.9}))      # slightly closer to A than to B
    far = add(con, cfg, "animals", vec(B))                     # clearly belongs to cooking
    r = groups.update(cfg, con)
    assert folder_of(con, cfg, near) == "animals"
    assert folder_of(con, cfg, far) == "cooking"
    assert r.moved == 1 and move_log(con) == [(far, "animals", "cooking", "better fit")]


def test_a_video_that_fits_nowhere_in_its_group_goes_to_unsorted(cfg, con):
    seed(con, cfg, "animals", A, n=4)
    odd = add(con, cfg, "animals", vec(D))
    r = groups.update(cfg, con)
    assert folder_of(con, cfg, odd) == "_unsorted" and r.to_unsorted == 1
    assert move_log(con) == [(odd, "animals", "_unsorted", "no longer fits")]


def test_small_groups_do_not_push_videos_out(cfg, con):
    seed(con, cfg, "pair", A, n=1)
    odd = add(con, cfg, "pair", vec(D))
    assert groups.update(cfg, con).moved == 0


def test_second_run_makes_no_moves(cfg, con):
    seed(con, cfg, "animals", A)
    seed(con, cfg, "cooking", B)
    add(con, cfg, "cooking", vec(A))
    add(con, cfg, "animals", vec(D))
    [add(con, cfg, "_unsorted", vec(C), caption="mountain lake") for _ in range(4)]
    add(con, cfg, "_unsorted", vec(B))
    first = groups.update(cfg, con)
    assert first.moved >= 5
    before = move_log(con)
    second = groups.update(cfg, con)
    assert second.moved == 0 and second.new_groups == 0 and move_log(con) == before


def test_locked_video_is_never_moved_but_counts_for_its_group(cfg, con):
    seed(con, cfg, "animals", A)
    seed(con, cfg, "cooking", B)
    stay = add(con, cfg, "animals", vec(B), locked=1)
    r = groups.update(cfg, con)
    assert r.moved == 0 and folder_of(con, cfg, stay) == "animals"
    # it moves once the lock is gone
    con.execute("UPDATE videos SET group_locked=0 WHERE id=?", (stay,))
    assert groups.update(cfg, con).moved == 1 and folder_of(con, cfg, stay) == "cooking"


def test_locked_members_shape_the_centroid(cfg, con):
    lone = add(con, cfg, "mine", vec(C), locked=1)             # a group made of one locked video
    cand = add(con, cfg, "_unsorted", vec(C))
    groups.update(cfg, con)
    assert folder_of(con, cfg, cand) == "mine"


# ------------------------------------------------------------------ locks set by rescan

def test_rescan_locks_a_move_between_groups_and_unlocks_a_move_to_unsorted(cfg, con):
    (v, *_), _ = seed(con, cfg, "animals", A), seed(con, cfg, "cooking", B)
    src = path_of(con, v)
    dest = cfg.folders.library / "cooking" / src.name
    os.rename(src, dest)
    r = rescan(cfg, con)
    assert r.rematched == 1
    assert con.execute("SELECT group_locked FROM videos WHERE id=?", (v,)).fetchone()[0] == 1

    (cfg.folders.library / "_unsorted").mkdir()
    os.rename(dest, cfg.folders.library / "_unsorted" / src.name)
    rescan(cfg, con)
    assert con.execute("SELECT group_locked FROM videos WHERE id=?", (v,)).fetchone()[0] == 0

    os.rename(cfg.folders.library / "_unsorted" / src.name, cfg.folders.library / src.name)
    rescan(cfg, con)                                           # library folder: still unlocked
    assert con.execute("SELECT group_locked FROM videos WHERE id=?", (v,)).fetchone()[0] == 0


def test_program_moves_are_not_seen_as_user_moves(cfg, con):
    seed(con, cfg, "animals", A)
    new = add(con, cfg, "_unsorted", vec(A))
    groups.update(cfg, con)
    r = rescan(cfg, con)
    assert (r.rematched, r.missing) == (0, 0)
    assert con.execute("SELECT group_locked FROM videos WHERE id=?", (new,)).fetchone()[0] == 0


def test_rename_inside_a_group_keeps_things_as_they_are(cfg, con):
    (v, *_) = seed(con, cfg, "animals", A)
    src = path_of(con, v)
    os.rename(src, src.with_name("renamed.mp4"))
    rescan(cfg, con)
    assert con.execute("SELECT group_locked FROM videos WHERE id=?", (v,)).fetchone()[0] == 0


# ------------------------------------------------------------------ copies

def test_exact_duplicate_copy_follows_its_original(cfg, con):
    seed(con, cfg, "animals", A)
    orig = add(con, cfg, "_unsorted", vec(A), content=b"same bytes")
    copy = add(con, cfg, "", None, status="duplicate", duplicate_of=orig, content=b"same bytes",
               name="copy.mp4")
    r = groups.update(cfg, con)
    assert folder_of(con, cfg, orig) == "animals" and folder_of(con, cfg, copy) == "animals"
    assert r.moved == 2 and r.copies_moved == 1
    assert groups.update(cfg, con).moved == 0
    assert (copy, "", "animals", "follows original") in move_log(con)


def test_a_copy_the_user_placed_stays(cfg, con):
    seed(con, cfg, "animals", A)
    seed(con, cfg, "cooking", B)
    orig = add(con, cfg, "animals", vec(A), content=b"x1")
    copy = add(con, cfg, "cooking", None, status="duplicate", duplicate_of=orig, content=b"x1",
               name="copy.mp4", locked=1)
    assert groups.update(cfg, con).moved == 0
    assert folder_of(con, cfg, copy) == "cooking"


# ------------------------------------------------------------------ splitting

def test_group_above_the_maximum_is_split_in_two(cfg, con):
    ids = [add(con, cfg, "big", vec(A, mix={C: 0.6}), caption="red balloons parade") for _ in range(4)]
    ids += [add(con, cfg, "big", vec(A, mix={D: 0.6}), caption="blue harbour boats") for _ in range(4)]
    r = groups.update(cfg, con)
    assert r.splits == 1 and r.moved == 4
    folders = [folder_of(con, cfg, v) for v in ids]
    assert sorted(set(folders)) != ["big"] and len(set(folders)) == 2 and "big" in folders
    assert folders[:4] == [folders[0]] * 4 and folders[4:] == [folders[4]] * 4
    new = next(f for f in folders if f != "big")
    assert (cfg.folders.library / new).is_dir() and r.split_list[0]["from"] == "big"
    assert groups.update(cfg, con).moved == 0


def test_locked_members_stay_when_a_group_is_split(cfg, con):
    keep = [add(con, cfg, "big", vec(A, mix={C: 0.6}), locked=1) for _ in range(4)]
    other = [add(con, cfg, "big", vec(A, mix={D: 0.6}), locked=1) for _ in range(2)]
    other += [add(con, cfg, "big", vec(A, mix={D: 0.6})) for _ in range(2)]
    groups.update(cfg, con)
    assert all(folder_of(con, cfg, v) == "big" for v in keep + other[:2])


# ------------------------------------------------------------------ clustering internals

def test_cluster_vectors_average_linkage_and_pool_cap(monkeypatch):
    p = groups.Params(0.5, 0.1, 0.6, 3, 50)
    V = np.stack([vec(t) for t in (A, B, C) for _ in range(12)] + [vec(D)])
    expected = [list(range(0, 12)), list(range(12, 24)), list(range(24, 36))]
    assert groups.cluster_vectors(V, p) == expected
    monkeypatch.setattr(groups, "POOL_CAP", 10)                # leader clustering first
    assert groups.cluster_vectors(V, p) == expected


def test_cluster_never_exceeds_the_maximum_size():
    p = groups.Params(0.5, 0.1, 0.6, 3, 5)
    V = np.stack([vec(A) for _ in range(12)])
    sizes = sorted(len(c) for c in groups.cluster_vectors(V, p))
    assert max(sizes) <= 5 and sum(sizes) >= 10


def test_split_two_is_deterministic():
    V = np.stack([vec(A, mix={C: 0.6}) for _ in range(5)] + [vec(A, mix={D: 0.6}) for _ in range(5)])
    one, two = groups.split_two(V), groups.split_two(V)
    assert (one == two).all() and one.sum() == 5 and len(set(one[:5])) == 1 and one[0] != one[9]


# ------------------------------------------------------------------ names

@pytest.mark.parametrize("raw, expected", [
    ('a<b>c:d"e/f\\g|h?i*j', "a b c d e f g h i j"),
    ("__hidden", "hidden"), (".dot", "dot"), ("  spaced   out  ", "spaced out"),
    ("trailing dot.", "trailing dot"), ("tab\tand\x01ctl", "tab and ctl"),
    ("CON", "CON group"), ("nul", "nul group"), ("com1", "com1 group"), ("LPT9", "LPT9 group"),
    ("aux.txt", "aux.txt group"), ("console", "console"),
    ("", ""), ("???", ""), ("___", ""),
])
def test_sanitize_folder_name(raw, expected):
    assert groups.sanitize_folder_name(raw) == expected


def test_sanitize_cuts_long_names_at_a_word_and_leaves_no_trailing_space():
    s = groups.sanitize_folder_name("word " * 30)
    assert len(s) <= groups.MAX_NAME and not s.endswith(" ") and s == s.strip()
    assert len(groups.sanitize_folder_name("x" * 100)) == groups.MAX_NAME
    assert not groups.sanitize_folder_name("a" * 39 + ". b").endswith((" ", "."))


def test_unique_folder_name_ignores_case():
    taken = {"cats", "cats 2"}
    assert groups.unique_folder_name("Cats", taken) == "Cats 3"
    assert groups.unique_folder_name("dogs", taken) == "dogs"
    assert groups.fallback_name({"group 1"}) == "group 2"


def test_distinctive_words_prefer_rare_shared_terms():
    terms = {i: {"video", "kitchen"} for i in range(1, 11)}
    for i in (1, 2, 3):
        terms[i] = terms[i] | {"pasta", "boiling"}
    terms[4] = terms[4] | {"pasta"}
    words = groups.distinctive_words([1, 2, 3], terms)
    assert words[:2] == ["boiling", "pasta"] or words[:2] == ["pasta", "boiling"]
    assert "kitchen" not in words[:2] and len(words) <= 4
    assert groups.distinctive_words([5, 6, 7], terms) != []  # shares only the common word: still a name or []


def test_new_group_names_are_unique_and_never_start_with_an_underscore(cfg, con):
    (cfg.folders.library / "Kettle stove").mkdir()            # an existing folder with the likely name
    for _ in range(3):
        add(con, cfg, "_unsorted", vec(B), caption="kettle stove")
    r = groups.update(cfg, con)
    (g,) = r.new_group_list
    assert g["name"].casefold() != "kettle stove" and not g["name"].startswith("_")
    assert g["name"].startswith("kettle stove") or g["name"].startswith("stove kettle")


def test_without_text_the_group_is_called_group_n(cfg, con):
    for _ in range(3):
        add(con, cfg, "_unsorted", vec(B))
    (g,) = groups.update(cfg, con).new_group_list
    assert g["name"] == "group 1"


# ------------------------------------------------------------------ folders

def test_emptied_folder_is_removed_but_not_when_other_files_are_in_it(cfg, con):
    seed(con, cfg, "cooking", B)
    lone = add(con, cfg, "old", vec(B))
    keeper = add(con, cfg, "old2", vec(B))
    (cfg.folders.library / "old2" / "notes.txt").write_text("keep me")
    r = groups.update(cfg, con)
    assert folder_of(con, cfg, lone) == "cooking" and folder_of(con, cfg, keeper) == "cooking"
    assert not (cfg.folders.library / "old").exists() and r.removed_folders == 1
    assert (cfg.folders.library / "old2" / "notes.txt").is_file()


def test_unsorted_folder_is_never_removed(cfg, con):
    seed(con, cfg, "animals", A)
    add(con, cfg, "_unsorted", vec(A))
    groups.update(cfg, con)
    assert (cfg.folders.library / "_unsorted").is_dir()


def test_failed_move_is_skipped_and_retried(cfg, con, monkeypatch):
    seed(con, cfg, "animals", A)
    new = add(con, cfg, "_unsorted", vec(A))
    before = path_of(con, new)

    def locked(src, folder):
        raise PermissionError("file in use")

    monkeypatch.setattr(groups, "move_unique", locked)
    r = groups.update(cfg, con)
    assert (r.moved, r.failed) == (0, 1) and path_of(con, new) == before and before.is_file()
    assert move_log(con) == [] and len(r.failures) == 1
    monkeypatch.undo()
    r = groups.update(cfg, con)
    assert r.moved == 1 and r.failed == 0 and folder_of(con, cfg, new) == "animals"


def test_move_never_overwrites(cfg, con):
    seed(con, cfg, "animals", A)
    (cfg.folders.library / "animals" / "same.mp4").write_bytes(b"other")
    new = add(con, cfg, "_unsorted", vec(A), name="same.mp4")
    groups.update(cfg, con)
    assert (cfg.folders.library / "animals" / "same.mp4").read_bytes() == b"other"
    assert path_of(con, new).name == "same (2).mp4" and path_of(con, new).is_file()


def test_videos_outside_the_library_and_in_hidden_folders_are_left_alone(cfg, con, tmp_path):
    seed(con, cfg, "animals", A)
    hidden = add(con, cfg, ".hidden", vec(A))
    assert groups.update(cfg, con).moved == 0 and folder_of(con, cfg, hidden) == ".hidden"
    assert groups.group_of(cfg, tmp_path / "elsewhere" / "x.mp4") is None
    assert groups.group_of(cfg, cfg.folders.library / "X.MP4") == ""
    assert groups.group_of(cfg, cfg.folders.library / "_UNSORTED" / "x.mp4") == ""
    assert groups.group_of(cfg, cfg.folders.library / "g" / "sub" / "x.mp4") == "g"


# ------------------------------------------------------------------ dry run, disabled, jobs

def test_dry_run_changes_nothing(cfg, con):
    seed(con, cfg, "animals", A)
    new = add(con, cfg, "_unsorted", vec(A))
    for _ in range(3):
        add(con, cfg, "_unsorted", vec(B), caption="kettle")
    files = sorted(p for p in cfg.folders.library.rglob("*") if p.is_file())
    paths = [tuple(r) for r in con.execute("SELECT id, path FROM videos ORDER BY id")]
    r = groups.run(cfg, con, dry_run=True)
    assert r.dry_run and r.moved == 4 and r.new_groups == 1
    assert sorted(p for p in cfg.folders.library.rglob("*") if p.is_file()) == files
    assert [tuple(x) for x in con.execute("SELECT id, path FROM videos ORDER BY id")] == paths
    assert move_log(con) == [] and con.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 0
    assert {m["video_id"] for m in r.moves} >= {new} and all("path" in m for m in r.moves)


def test_real_run_records_a_job(cfg, con):
    seed(con, cfg, "animals", A)
    add(con, cfg, "_unsorted", vec(A))
    r = groups.run(cfg, con)
    job = con.execute("SELECT kind, status, counts FROM jobs").fetchone()
    assert (job["kind"], job["status"]) == ("regroup", "done") and '"moved": 1' in job["counts"]
    assert r.job_id and set(r.report()) >= {"moves", "new_groups", "splits"}


def test_disabled_does_nothing(cfg, con):
    seed(con, cfg, "animals", A)
    new = add(con, cfg, "_unsorted", vec(A))
    off = replace(cfg, groups=replace(cfg.groups, enabled=False))
    r = groups.run(off, con)
    assert r.moved == 0 and not r.enabled and folder_of(con, cfg, new) == "_unsorted"
    assert groups.update_quietly(off, con) is None and con.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 0


def test_update_quietly_never_raises(cfg, con, monkeypatch):
    monkeypatch.setattr(groups, "plan_groups", lambda *a, **k: 1 / 0)
    seed(con, cfg, "animals", A)
    assert groups.update_quietly(cfg, con) is None


def test_missing_and_vectorless_videos_are_skipped(cfg, con):
    seed(con, cfg, "animals", A)
    gone = add(con, cfg, "_unsorted", vec(A))
    con.execute("UPDATE videos SET missing=1 WHERE id=?", (gone,))
    novec = add(con, cfg, "_unsorted", vec(A))
    con.execute("DELETE FROM clip_vec WHERE clip_id IN (SELECT id FROM clips WHERE video_id=?)", (novec,))
    r = groups.update(cfg, con)
    assert r.moved == 0 and r.videos == 3


# ------------------------------------------------------------------ config

def test_groups_config_defaults_and_validation(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('[folders]\ninbox="i"\nlibrary="l"\n')
    g = load_config(p).groups
    assert g.enabled and g.unsorted_folder == "_unsorted" and g.min_group_size == 3 and g.max_group_size == 150
    assert g.assign_threshold <= g.cluster_threshold
    for bad in ('assign_threshold = 0', 'cluster_threshold = 1.5', 'move_margin = -0.1',
                'min_group_size = 1', 'max_group_size = 5', 'unsorted_folder = "a/b"',
                'unsorted_folder = ""', 'unsorted_folder = ".x"', 'nope = 1'):
        p.write_text(f'[folders]\ninbox="i"\nlibrary="l"\n[groups]\n{bad}\n')
        with pytest.raises(ConfigError):
            load_config(p)


# ------------------------------------------------------------------ ingest

@needs_ffmpeg
def test_ingest_finishes_into_the_unsorted_folder(cfg, con, media):
    from videosearch.ingest import Ingest

    drop(media["red"], cfg.folders.inbox)
    r = Ingest(cfg, con).run()
    assert r.done == 1 and "regrouped" in r.counts()
    (v,) = con.execute("SELECT path FROM videos").fetchall()
    assert v["path"] == str(cfg.folders.library / "_unsorted" / "red.mp4")
    assert (cfg.folders.library / "_unsorted" / "red.mp4").is_file()


@needs_ffmpeg
def test_ingest_without_grouping_uses_the_library_folder(cfg, con, media):
    from videosearch.ingest import Ingest

    off = replace(cfg, groups=replace(cfg.groups, enabled=False))
    drop(media["red"], off.folders.inbox)
    Ingest(off, con).run()
    assert (off.folders.library / "red.mp4").is_file()


@needs_ffmpeg
def test_ingest_then_regroups_new_videos(cfg, con, media):
    from videosearch.ingest import Ingest

    seed(con, cfg, "stuff", A)
    drop(media["red"], cfg.folders.inbox)
    # the fake embedder's vector for the new video is unrelated to the seeded group
    r = Ingest(cfg, con).run()
    assert r.done == 1 and r.regrouped == 0
    assert (cfg.folders.library / "_unsorted" / "red.mp4").is_file()


# ------------------------------------------------------------------ CLI

def test_cli_regroup_dry_run_and_real(cfg, con, config_file, capsys):
    p = Path(config_file)
    p.write_text(p.read_text().replace("enabled = false", "enabled = true"))
    seed(con, cfg, "animals", A)
    new = add(con, cfg, "_unsorted", vec(A), name="fresh.mp4")
    con.close()
    assert main(["-c", str(config_file), "regroup", "--dry-run", "-v"]) == 0
    out = capsys.readouterr().out
    assert "would move 1" in out and "fresh.mp4" in out and "dry run" in out
    assert (cfg.folders.library / "_unsorted" / "fresh.mp4").is_file()
    assert main(["-c", str(config_file), "regroup"]) == 0
    assert "moved 1 file" in capsys.readouterr().out
    assert (cfg.folders.library / "animals" / "fresh.mp4").is_file()
    assert main(["-c", str(config_file), "regroup"]) == 0
    assert "moved 0 file" in capsys.readouterr().out


def test_cli_regroup_when_disabled(cfg, con, config_file, capsys):
    assert main(["-c", str(config_file), "regroup"]) == 0
    assert "turned off" in capsys.readouterr().out


def test_cli_regroup_is_refused_while_a_job_runs(cfg, con, config_file):
    from videosearch.joblock import job_lock

    Path(config_file).write_text(Path(config_file).read_text().replace("enabled = false", "enabled = true"))
    lock = job_lock(cfg.folders.data, "ingest")
    try:
        assert main(["-c", str(config_file), "regroup"]) == 3
    finally:
        lock.release()


# ------------------------------------------------------------------ service

def test_api_regroup_job_and_moves(cfg, con):
    seed(con, cfg, "animals", A)
    new = add(con, cfg, "_unsorted", vec(A), name="fresh.mp4")
    con.close()
    searcher = Searcher(cfg.folders.db_path, sidecars=cfg.folders.sidecars)
    client = TestClient(create_app(cfg, searcher=searcher), base_url="http://localhost:8700")
    assert client.get("/api/groups/moves").json()["moves"] == []
    r = client.post("/api/regroup")
    assert r.status_code == 200 and r.json()["job"]["kind"] == "regroup"
    assert client.app.state.jobs.wait(30)
    job = client.get("/api/jobs/current").json()["job"]
    assert job["status"] == "done" and job["counts"]["moved"] == 1
    assert job["report"]["moves"][0]["file"] == "fresh.mp4"
    moves = client.get("/api/groups/moves", params={"limit": 5}).json()
    assert moves["enabled"] and len(moves["moves"]) == 1
    m = moves["moves"][0]
    assert (m["file_name"], m["from_folder"], m["to_folder"]) == ("fresh.mp4", "_unsorted", "animals")
    assert m["windows_path"].endswith("fresh.mp4")
    assert client.get("/api/groups/moves", params={"limit": 0}).status_code == 422


def test_api_regroup_refused_when_disabled(cfg, con):
    off = replace(cfg, groups=replace(cfg.groups, enabled=False))
    con.close()
    client = TestClient(create_app(off, searcher=Searcher(off.folders.db_path, sidecars=off.folders.sidecars)),
                        base_url="http://localhost:8700")
    assert client.post("/api/regroup").status_code == 409


def test_page_has_the_regroup_ui():
    web = Path(__file__).parents[1] / "src" / "videosearch" / "web"
    html, js = (web / "index.html").read_text(), (web / "app.js").read_text()
    assert 'id="btn-regroup"' in html and 'id="moves-list"' in html and 'id="regroup-result"' in html
    assert "/api/regroup" in js and "/api/groups/moves" in js
