"""Automatic grouping by subject: profiles, planning, moving, locks, naming, renames, the ingest
hook, CLI and service."""

import os
import time
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from videosearch import db, groups
from videosearch.cli import main
from videosearch.config import ConfigError, Groups, ensure_folders, load_config
from videosearch.fsutil import sha256_file
from videosearch.rescan import rescan
from videosearch.search import Searcher
from videosearch.service import create_app
from test_ingest import drop, media  # noqa: F401  (fixtures)
from test_embed import needs_ffmpeg

OLD = time.time() - 3600


@pytest.fixture
def cfg(config_file):
    c = load_config(config_file)
    ensure_folders(c)
    return replace(c, groups=Groups(enabled=True, unsorted_folder="_unsorted", min_group_size=3,
                                    max_group_size=6))


@pytest.fixture
def con(cfg):
    con = db.connect(cfg.folders.db_path)
    yield con
    con.close()


_n = [0]


def add(con, cfg, folder, subjects, *, name=None, locked=0, status="done", duplicate_of=None,
        content=None, clips=None):
    """An indexed video with a real file in `library/<folder>`. `subjects` is the comma-separated
    subjects of its one clip (None: the stage has not run); `clips` is a list of
    (start, end, subjects) for several clips instead."""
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
        for idx, (start, end, subs) in enumerate(clips or [(0, 10, subjects)]):
            con.execute("INSERT INTO clips(video_id, idx, start_s, end_s, subjects) VALUES (?, ?, ?, ?, ?)",
                        (vid, idx, start, end, subs))
    return vid


def folder_of(con, cfg, vid):
    return groups.top_folder(cfg, con.execute("SELECT path FROM videos WHERE id=?", (vid,)).fetchone()[0])


def path_of(con, vid):
    return Path(con.execute("SELECT path FROM videos WHERE id=?", (vid,)).fetchone()[0])


def seed(con, cfg, folder, subjects, n=3, **kw):
    return [add(con, cfg, folder, subjects, **kw) for _ in range(n)]


def move_log(con):
    return [tuple(r) for r in con.execute(
        "SELECT video_id, from_folder, to_folder, reason FROM group_moves ORDER BY id")]


def flag(con, a, b, status="flagged"):
    a, b = min(a, b), max(a, b)
    con.execute("INSERT INTO near_duplicates(video_a, video_b, score, status) VALUES (?, ?, 0.95, ?)",
                (a, b, status))


# ------------------------------------------------------------------ subject profiles

def test_profile_weights_use_position_and_clip_share():
    p = groups.build_profile([(30.0, ["cat", "dog"]), (10.0, ["dog", "cat", "sofa"])])
    assert p.weights["cat"] == pytest.approx(0.75 * 1.0 + 0.25 * 0.6)
    assert p.weights["dog"] == pytest.approx(0.75 * 0.6 + 0.25 * 1.0)
    assert p.weights["sofa"] == pytest.approx(0.25 * 0.4)
    assert p.primary == "cat" and p.others() == ["dog"]          # sofa is below 40% of the primary


def test_profile_equal_shares_without_durations_and_none_without_subjects():
    p = groups.build_profile([(None, ["cat"]), (10.0, ["dog"])])
    assert p.weights == {"cat": 0.5, "dog": 0.5}
    assert p.primary == "cat"                                    # tie: first appearance
    assert groups.build_profile([(5.0, [])]) is None and groups.build_profile([]) is None


def test_primary_tie_goes_to_first_appearance_then_alphabet():
    assert groups.build_profile([(5.0, ["zebra"]), (5.0, ["apple"])]).primary == "zebra"
    assert groups.build_profile([(5.0, ["b", "a"])]).primary == "b"
    assert groups.build_profile([(5.0, ["b"]), (5.0, ["a"])]).primary == "b"


def test_generic_primary_gives_way_to_a_specific_subject():
    assert groups.build_profile([(5.0, ["man", "cat"])]).primary == "cat"          # 0.6 >= half of 1.0
    assert groups.build_profile([(5.0, ["video game", "minecraft"])]).primary == "minecraft"
    assert groups.build_profile([(5.0, ["man", "woman", "person", "cat"])]).primary == "man"   # 0.3 < 0.5
    assert groups.build_profile([(5.0, ["man", "woman"])]).primary == "man"        # all generic
    p = groups.build_profile([(5.0, ["man", "cat"])])
    assert "man" not in p.others()                               # a generic subject never counts as a second one


# ------------------------------------------------------------------ assignment

def test_unsorted_video_joins_the_group_keyed_by_its_primary_subject(cfg, con):
    seed(con, cfg, "cat", "cat")
    seed(con, cfg, "dog", "dog")
    new = add(con, cfg, "_unsorted", "cat, sofa")
    other = add(con, cfg, "_unsorted", "tractor")
    r = groups.update(cfg, con)
    assert (r.videos, r.groups, r.moved, r.new_groups) == (8, 2, 1, 0)
    assert folder_of(con, cfg, new) == "cat" and (cfg.folders.library / "cat" / path_of(con, new).name).is_file()
    assert folder_of(con, cfg, other) == "_unsorted"
    assert move_log(con) == [(new, "_unsorted", "cat", "assigned")]


def test_a_new_group_is_named_after_the_subject_and_needs_the_minimum_size(cfg, con):
    seed(con, cfg, "cat", "cat")
    two = [add(con, cfg, "_unsorted", "red kettle") for _ in range(2)]
    r = groups.update(cfg, con)
    assert r.moved == 0 and r.new_groups == 0
    three = two + [add(con, cfg, "", "red kettle, stove")]               # library folder itself
    r = groups.update(cfg, con)
    assert (r.new_groups, r.moved) == (1, 3)
    assert {folder_of(con, cfg, v) for v in three} == {"red kettle"}
    assert (cfg.folders.library / "red kettle").is_dir() and r.new_group_list == [{"name": "red kettle", "size": 3}]
    assert {m[3] for m in move_log(con)} == {"new group"}


def test_new_group_name_is_unique_and_safe(cfg, con):
    (cfg.folders.library / "Kettle").mkdir()                      # a folder with that name exists
    for _ in range(3):
        add(con, cfg, "_unsorted", "kettle")
    (g,) = groups.update(cfg, con).new_group_list
    assert g["name"] == "kettle 2"
    for _ in range(3):
        add(con, cfg, "_unsorted", "nul")
    assert {g["name"] for g in groups.update(cfg, con).new_group_list} == {"nul group"}


def test_generic_subjects_do_not_name_a_group_when_something_specific_is_there(cfg, con):
    ids = [add(con, cfg, "_unsorted", "man, cat") for _ in range(3)]
    groups.update(cfg, con)
    assert {folder_of(con, cfg, v) for v in ids} == {"cat"}
    men = [add(con, cfg, "_unsorted", "man") for _ in range(3)]
    groups.update(cfg, con)
    assert {folder_of(con, cfg, v) for v in men} == {"man"}       # a "man" folder is legitimate


def test_a_secondary_subject_with_decent_weight_finds_an_existing_group(cfg, con):
    seed(con, cfg, "cat", "cat")
    weak = add(con, cfg, "_unsorted", "tractor, cat")                # cat has 0.6 of the weight
    faint = add(con, cfg, "_unsorted", "tractor, a, b, c, cat")     # cat has 0.2: too little
    groups.update(cfg, con)
    assert folder_of(con, cfg, weak) == "cat" and folder_of(con, cfg, faint) == "_unsorted"


def test_a_video_in_the_wrong_folder_moves_to_its_subject_folder(cfg, con):
    seed(con, cfg, "cat", "cat", n=4)
    seed(con, cfg, "dog", "dog", n=4)
    rabbit = add(con, cfg, "cat", "rabbit")
    dog = add(con, cfg, "cat", "dog")
    r = groups.update(cfg, con)
    assert folder_of(con, cfg, dog) == "dog" and folder_of(con, cfg, rabbit) == "_unsorted"
    assert (rabbit, "cat", "_unsorted", "no longer fits") in move_log(con)
    assert (dog, "cat", "dog", "better fit") in move_log(con) and r.to_unsorted == 1


def test_stability_a_video_stays_where_its_key_is_among_its_subjects(cfg, con):
    seed(con, cfg, "cat", "cat", n=4)
    seed(con, cfg, "dog", "dog", n=4)
    both = add(con, cfg, "cat", "dog, cat")                        # equally at home in both
    assert groups.update(cfg, con).moved == 0 and folder_of(con, cfg, both) == "cat"


def test_videos_without_subjects_are_never_moved(cfg, con):
    seed(con, cfg, "cat", "cat")
    none = add(con, cfg, "dog", None)
    waiting = add(con, cfg, "_unsorted", None)
    assert groups.update(cfg, con).moved == 0
    assert folder_of(con, cfg, none) == "dog" and folder_of(con, cfg, waiting) == "_unsorted"


def test_second_run_makes_no_moves(cfg, con):
    seed(con, cfg, "cat", "cat")
    seed(con, cfg, "dog", "dog")
    add(con, cfg, "dog", "cat")
    add(con, cfg, "cat", "tractor")
    [add(con, cfg, "_unsorted", "mountain lake") for _ in range(4)]
    add(con, cfg, "_unsorted", "dog, cat")
    first = groups.update(cfg, con)
    assert first.moved >= 4
    before = move_log(con)
    second = groups.update(cfg, con)
    assert second.moved == 0 and second.new_groups == 0 and move_log(con) == before


def test_locked_video_is_never_moved_but_counts_for_its_group(cfg, con):
    seed(con, cfg, "cat", "cat")
    seed(con, cfg, "dog", "dog")
    stay = add(con, cfg, "cat", "dog", locked=1)
    r = groups.update(cfg, con)
    assert r.moved == 0 and folder_of(con, cfg, stay) == "cat"
    con.execute("UPDATE videos SET group_locked=0 WHERE id=?", (stay,))
    assert groups.update(cfg, con).moved == 1 and folder_of(con, cfg, stay) == "dog"


def test_locked_members_give_a_folder_its_key(cfg, con):
    add(con, cfg, "mine", "tractor", locked=1)                     # a folder made of one locked video
    cand = add(con, cfg, "_unsorted", "tractor")
    groups.update(cfg, con)
    assert folder_of(con, cfg, cand) == "mine"


def test_folders_with_the_same_key_merge(cfg, con):
    a = seed(con, cfg, "cats one", "cat", n=4)
    b = seed(con, cfg, "cats two", "cat", n=2)
    r = groups.update(cfg, con)
    assert {folder_of(con, cfg, v) for v in a + b} == {"cat"}
    assert not (cfg.folders.library / "cats two").exists() and r.removed_folders >= 1


# ------------------------------------------------------------------ renames

def test_a_folder_with_a_clear_key_is_renamed_not_emptied(cfg, con):
    ids = seed(con, cfg, "black setting feature", "cat", n=4) + [add(con, cfg, "black setting feature", "rabbit")]
    paths = {v: path_of(con, v).name for v in ids}
    r = groups.update(cfg, con)
    assert r.renamed == 1 and r.rename_list == [{"from": "black setting feature", "to": "cat", "size": 5}]
    assert not (cfg.folders.library / "black setting feature").exists()
    assert all(folder_of(con, cfg, v) == "cat" for v in ids[:4])
    assert all(path_of(con, v).is_file() and path_of(con, v).name == paths[v] for v in ids[:4])
    assert folder_of(con, cfg, ids[4]) == "_unsorted"                # the rabbit left
    log_ = move_log(con)
    assert [m for m in log_ if m[3] == "renamed"] == [(v, "black setting feature", "cat", "renamed") for v in ids]
    assert groups.update(cfg, con).moved == 0


def test_rename_dry_run_and_folders_with_locked_files_or_taken_names(cfg, con):
    ids = seed(con, cfg, "vague", "cat", n=3)
    r = groups.update(cfg, con, dry_run=True)
    assert r.renamed == 1 and (cfg.folders.library / "vague").is_dir() and not (cfg.folders.library / "cat").exists()
    assert folder_of(con, cfg, ids[0]) == "vague" and move_log(con) == []
    # the user's own folder (a locked member) keeps its name; its key is still used
    seed(con, cfg, "mine", "dog", n=2)
    add(con, cfg, "mine", "dog", locked=1)
    r = groups.update(cfg, con)
    assert [x["to"] for x in r.rename_list] == ["cat"] and (cfg.folders.library / "mine").is_dir()


def test_rename_picks_a_free_name_and_never_overwrites(cfg, con):
    (cfg.folders.library / "cat").mkdir()
    (cfg.folders.library / "cat" / "note.txt").write_text("x")
    seed(con, cfg, "vague", "cat", n=3)
    r = groups.update(cfg, con)
    assert r.rename_list[0]["to"] == "cat 2" and (cfg.folders.library / "cat" / "note.txt").is_file()


def test_failed_rename_changes_nothing(cfg, con, monkeypatch):
    ids = seed(con, cfg, "vague", "cat", n=3)
    before = [path_of(con, v) for v in ids]

    def busy(src, dst):
        raise PermissionError("in use")

    monkeypatch.setattr(groups.os, "rename", busy)
    r = groups.update(cfg, con)
    assert r.renamed == 0 and r.failed == 1 and [path_of(con, v) for v in ids] == before
    assert all(p.is_file() for p in before) and move_log(con) == []


# ------------------------------------------------------------------ broad categories

def test_category_of():
    from videosearch.subjects import category_of

    assert category_of("penguin") == "animal" and category_of("tank") == "vehicle"
    assert category_of("police car") == "vehicle"                   # by the last word
    assert category_of("video game") == "video game" and category_of("minecraft") == "video game"
    assert category_of("zorblat") is None and category_of("") is None


def test_one_off_subjects_share_a_category_folder(cfg, con):
    ids = [add(con, cfg, "_unsorted", s) for s in ("penguin, snow", "frog", "pigeon")]
    other = add(con, cfg, "_unsorted", "tractor, field")
    r = groups.update(cfg, con)
    assert {folder_of(con, cfg, v) for v in ids} == {"animal"} and r.new_group_list == [{"name": "animal", "size": 3}]
    assert folder_of(con, cfg, other) == "_unsorted"                  # one vehicle is not a folder
    assert groups.update(cfg, con).moved == 0                          # stable


def test_a_specific_folder_wins_over_the_category(cfg, con):
    seed(con, cfg, "cat", "cat")
    cat = add(con, cfg, "_unsorted", "cat")
    odd = [add(con, cfg, "_unsorted", s) for s in ("frog", "pigeon", "penguin")]
    groups.update(cfg, con)
    assert folder_of(con, cfg, cat) == "cat" and {folder_of(con, cfg, v) for v in odd} == {"animal"}


def test_a_subject_with_enough_videos_leaves_the_category_folder(cfg, con):
    odd = [add(con, cfg, "_unsorted", s) for s in ("frog", "pigeon", "penguin")]
    groups.update(cfg, con)
    assert {folder_of(con, cfg, v) for v in odd} == {"animal"}
    more = [add(con, cfg, "_unsorted", "penguin") for _ in range(2)]
    r = groups.update(cfg, con)
    penguins = [odd[2]] + more
    assert {folder_of(con, cfg, v) for v in penguins} == {"penguin"}
    assert folder_of(con, cfg, odd[0]) == "animal" and folder_of(con, cfg, odd[1]) == "animal"
    assert groups.update(cfg, con).moved == 0 and r.new_group_list == [{"name": "penguin", "size": 3}]


def test_specific_game_is_its_own_folder_when_there_are_enough_else_video_game(cfg, con):
    seed(con, cfg, "video game", "video game")
    one = add(con, cfg, "_unsorted", "video game, minecraft")
    groups.update(cfg, con)
    assert folder_of(con, cfg, one) == "video game"
    extra = [add(con, cfg, "_unsorted", "minecraft") for _ in range(2)]
    groups.update(cfg, con)
    assert {folder_of(con, cfg, v) for v in [one] + extra} == {"minecraft"}
    assert groups.update(cfg, con).moved == 0


def test_last_resort_is_a_generic_secondary_folder(cfg, con):
    seed(con, cfg, "man", "man")
    v = add(con, cfg, "_unsorted", "hat, man")                         # hat is the primary, one of a kind
    other = add(con, cfg, "_unsorted", "zorblat, quux")
    groups.update(cfg, con)
    assert folder_of(con, cfg, v) == "man" and folder_of(con, cfg, other) == "_unsorted"
    assert groups.update(cfg, con).moved == 0


# ------------------------------------------------------------------ big groups

def test_group_above_the_maximum_is_split_by_the_common_secondary_subject(cfg, con):
    ids = [add(con, cfg, "cat", "cat, dog") for _ in range(4)]
    ids += [add(con, cfg, "cat", "cat, sofa") for _ in range(4)]
    r = groups.update(cfg, con)
    assert r.splits == 1 and r.moved == 4
    folders = [folder_of(con, cfg, v) for v in ids]
    assert sorted(set(folders)) == ["cat", "cat dog"] or sorted(set(folders)) == ["cat", "cat sofa"]
    assert len({f for f in folders[:4]}) == 1 and len({f for f in folders[4:]}) == 1
    assert r.split_list[0]["from"] == "cat" and r.split_list[0]["size"] == 4
    assert groups.update(cfg, con).moved == 0
    again = add(con, cfg, "_unsorted", "cat, dog" if folders[0] == "cat dog" else "cat, sofa")
    groups.update(cfg, con)
    assert folder_of(con, cfg, again) == folders[0]                  # new videos find the two-part folder


def test_split_keeps_locked_members_and_the_minimum_on_both_sides(cfg, con):
    keep = [add(con, cfg, "cat", "cat, dog", locked=1) for _ in range(4)]
    mix = [add(con, cfg, "cat", "cat, dog") for _ in range(2)] + [add(con, cfg, "cat", "cat, sofa") for _ in range(2)]
    groups.update(cfg, con)
    assert all(folder_of(con, cfg, v) == "cat" for v in keep)
    assert all(folder_of(con, cfg, v) == "cat" for v in mix)          # too few unlocked movers: left big


# ------------------------------------------------------------------ near-duplicates

def test_near_duplicates_end_up_in_one_folder(cfg, con):
    seed(con, cfg, "cat", "cat")
    seed(con, cfg, "dog", "dog")
    low = add(con, cfg, "cat", "cat")
    high = add(con, cfg, "dog", "dog")
    flag(con, low, high)
    groups.update(cfg, con)
    assert folder_of(con, cfg, low) == "cat" and folder_of(con, cfg, high) == "cat"
    assert (high, "dog", "cat", "near duplicate") in move_log(con)
    assert groups.update(cfg, con).moved == 0                          # stable on the next run


def test_dismissed_pairs_count_too_and_a_locked_video_is_the_anchor(cfg, con):
    seed(con, cfg, "cat", "cat")
    seed(con, cfg, "dog", "dog")
    free = add(con, cfg, "cat", "cat")
    pinned = add(con, cfg, "dog", "dog", locked=1)
    flag(con, free, pinned, "dismissed")
    groups.update(cfg, con)
    assert folder_of(con, cfg, free) == "dog" and folder_of(con, cfg, pinned) == "dog"


def test_near_duplicate_chains_end_in_one_folder(cfg, con):
    seed(con, cfg, "cat", "cat")
    seed(con, cfg, "dog", "dog")
    seed(con, cfg, "bird", "bird")
    a = add(con, cfg, "cat", "cat")
    b = add(con, cfg, "dog", "dog")
    c = add(con, cfg, "bird", "bird")
    flag(con, a, b)
    flag(con, b, c)
    groups.update(cfg, con)
    assert {folder_of(con, cfg, v) for v in (a, b, c)} == {"cat"}


def test_near_duplicate_with_a_video_without_subjects_follows_it(cfg, con):
    seed(con, cfg, "cat", "cat")
    seed(con, cfg, "dog", "dog")
    nosubj = add(con, cfg, "dog", None)
    other = add(con, cfg, "cat", "cat")
    flag(con, other, nosubj)
    groups.update(cfg, con)
    assert folder_of(con, cfg, nosubj) == "dog" and folder_of(con, cfg, other) == "dog"


def test_rescan_locks_a_move_between_groups_and_unlocks_a_move_to_unsorted(cfg, con):
    (v, *_), _ = seed(con, cfg, "cat", "cat"), seed(con, cfg, "dog", "dog")
    src = path_of(con, v)
    dest = cfg.folders.library / "dog" / src.name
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
    seed(con, cfg, "cat", "cat")
    new = add(con, cfg, "_unsorted", "cat")
    groups.update(cfg, con)
    r = rescan(cfg, con)
    assert (r.rematched, r.missing) == (0, 0)
    assert con.execute("SELECT group_locked FROM videos WHERE id=?", (new,)).fetchone()[0] == 0


def test_rename_inside_a_group_keeps_things_as_they_are(cfg, con):
    (v, *_) = seed(con, cfg, "cat", "cat")
    src = path_of(con, v)
    os.rename(src, src.with_name("renamed.mp4"))
    rescan(cfg, con)
    assert con.execute("SELECT group_locked FROM videos WHERE id=?", (v,)).fetchone()[0] == 0


# ------------------------------------------------------------------ copies

def test_exact_duplicate_copy_follows_its_original(cfg, con):
    seed(con, cfg, "cat", "cat")
    orig = add(con, cfg, "_unsorted", "cat", content=b"same bytes")
    copy = add(con, cfg, "", None, status="duplicate", duplicate_of=orig, content=b"same bytes",
               name="copy.mp4")
    r = groups.update(cfg, con)
    assert folder_of(con, cfg, orig) == "cat" and folder_of(con, cfg, copy) == "cat"
    assert r.moved == 2 and r.copies_moved == 1
    assert groups.update(cfg, con).moved == 0
    assert (copy, "", "cat", "follows original") in move_log(con)


def test_a_copy_the_user_placed_stays(cfg, con):
    seed(con, cfg, "cat", "cat")
    seed(con, cfg, "dog", "dog")
    orig = add(con, cfg, "cat", "cat", content=b"x1")
    copy = add(con, cfg, "dog", None, status="duplicate", duplicate_of=orig, content=b"x1",
               name="copy.mp4", locked=1)
    assert groups.update(cfg, con).moved == 0
    assert folder_of(con, cfg, copy) == "dog"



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


# ------------------------------------------------------------------ folders

def test_emptied_folder_is_removed_but_not_when_other_files_are_in_it(cfg, con):
    seed(con, cfg, "dog", "dog")
    lone = add(con, cfg, "old", "dog")
    keeper = add(con, cfg, "old2", "dog")
    (cfg.folders.library / "old2" / "notes.txt").write_text("keep me")
    r = groups.update(cfg, con)
    assert folder_of(con, cfg, lone) == "dog" and folder_of(con, cfg, keeper) == "dog"
    assert not (cfg.folders.library / "old").exists() and r.removed_folders == 1
    assert (cfg.folders.library / "old2" / "notes.txt").is_file()


def test_unsorted_folder_is_never_removed(cfg, con):
    seed(con, cfg, "cat", "cat")
    add(con, cfg, "_unsorted", "cat")
    groups.update(cfg, con)
    assert (cfg.folders.library / "_unsorted").is_dir()


def test_failed_move_is_skipped_and_retried(cfg, con, monkeypatch):
    seed(con, cfg, "cat", "cat")
    new = add(con, cfg, "_unsorted", "cat")
    before = path_of(con, new)

    def locked(src, folder):
        raise PermissionError("file in use")

    monkeypatch.setattr(groups, "move_unique", locked)
    r = groups.update(cfg, con)
    assert (r.moved, r.failed) == (0, 1) and path_of(con, new) == before and before.is_file()
    assert move_log(con) == [] and len(r.failures) == 1
    monkeypatch.undo()
    r = groups.update(cfg, con)
    assert r.moved == 1 and r.failed == 0 and folder_of(con, cfg, new) == "cat"


def test_move_never_overwrites(cfg, con):
    seed(con, cfg, "cat", "cat")
    (cfg.folders.library / "cat" / "same.mp4").write_bytes(b"other")
    new = add(con, cfg, "_unsorted", "cat", name="same.mp4")
    groups.update(cfg, con)
    assert (cfg.folders.library / "cat" / "same.mp4").read_bytes() == b"other"
    assert path_of(con, new).name == "same (2).mp4" and path_of(con, new).is_file()


def test_videos_outside_the_library_and_in_hidden_folders_are_left_alone(cfg, con, tmp_path):
    seed(con, cfg, "cat", "cat")
    hidden = add(con, cfg, ".hidden", "cat")
    assert groups.update(cfg, con).moved == 0 and folder_of(con, cfg, hidden) == ".hidden"
    assert groups.group_of(cfg, tmp_path / "elsewhere" / "x.mp4") is None
    assert groups.group_of(cfg, cfg.folders.library / "X.MP4") == ""
    assert groups.group_of(cfg, cfg.folders.library / "_UNSORTED" / "x.mp4") == ""
    assert groups.group_of(cfg, cfg.folders.library / "g" / "sub" / "x.mp4") == "g"


# ------------------------------------------------------------------ dry run, disabled, jobs

def test_dry_run_changes_nothing(cfg, con):
    seed(con, cfg, "cat", "cat")
    new = add(con, cfg, "_unsorted", "cat")
    for _ in range(3):
        add(con, cfg, "_unsorted", "kettle")
    files = sorted(p for p in cfg.folders.library.rglob("*") if p.is_file())
    paths = [tuple(r) for r in con.execute("SELECT id, path FROM videos ORDER BY id")]
    r = groups.run(cfg, con, dry_run=True)
    assert r.dry_run and r.moved == 4 and r.new_groups == 1
    assert sorted(p for p in cfg.folders.library.rglob("*") if p.is_file()) == files
    assert [tuple(x) for x in con.execute("SELECT id, path FROM videos ORDER BY id")] == paths
    assert move_log(con) == [] and con.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 0
    assert {m["video_id"] for m in r.moves} >= {new} and all("path" in m for m in r.moves)


def test_real_run_records_a_job(cfg, con):
    seed(con, cfg, "cat", "cat")
    add(con, cfg, "_unsorted", "cat")
    r = groups.run(cfg, con)
    job = con.execute("SELECT kind, status, counts FROM jobs").fetchone()
    assert (job["kind"], job["status"]) == ("regroup", "done") and '"moved": 1' in job["counts"]
    assert r.job_id and set(r.report()) >= {"moves", "new_groups", "splits", "renames"}


def test_disabled_does_nothing(cfg, con):
    seed(con, cfg, "cat", "cat")
    new = add(con, cfg, "_unsorted", "cat")
    off = replace(cfg, groups=replace(cfg.groups, enabled=False))
    r = groups.run(off, con)
    assert r.moved == 0 and not r.enabled and folder_of(con, cfg, new) == "_unsorted"
    assert groups.update_quietly(off, con) is None and con.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 0


def test_update_quietly_never_raises(cfg, con, monkeypatch):
    monkeypatch.setattr(groups, "plan_groups", lambda *a, **k: 1 / 0)
    seed(con, cfg, "cat", "cat")
    assert groups.update_quietly(cfg, con) is None


def test_missing_videos_are_skipped(cfg, con):
    seed(con, cfg, "cat", "cat")
    gone = add(con, cfg, "_unsorted", "cat")
    con.execute("UPDATE videos SET missing=1 WHERE id=?", (gone,))
    r = groups.update(cfg, con)
    assert r.moved == 0 and r.videos == 3


# ------------------------------------------------------------------ config

def test_groups_config_defaults_and_validation(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('[folders]\ninbox="i"\nlibrary="l"\n')
    g = load_config(p).groups
    assert g.enabled and g.unsorted_folder == "_unsorted" and g.min_group_size == 3 and g.max_group_size == 150
    for bad in ('min_group_size = 1', 'max_group_size = 5', 'unsorted_folder = "a/b"',
                'unsorted_folder = ""', 'unsorted_folder = ".x"', 'nope = 1'):
        p.write_text(f'[folders]\ninbox="i"\nlibrary="l"\n[groups]\n{bad}\n')
        with pytest.raises(ConfigError):
            load_config(p)


def test_old_embedding_based_keys_are_ignored_with_a_warning(tmp_path, caplog):
    p = tmp_path / "c.toml"
    p.write_text('[folders]\ninbox="i"\nlibrary="l"\n[groups]\nassign_threshold = 0.5\n'
                 'move_margin = 0.1\ncluster_threshold = 0.6\nmin_group_size = 4\n')
    with caplog.at_level("WARNING"):
        g = load_config(p).groups
    assert g.min_group_size == 4 and not hasattr(g, "assign_threshold")
    assert "assign_threshold" in caplog.text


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

    seed(con, cfg, "tractor", "tractor")
    drop(media["red"], cfg.folders.inbox)
    # the subjects stage gives the new video "cat, man": no group for it
    r = Ingest(cfg, con).run()
    assert r.done == 1 and r.regrouped == 0
    assert (cfg.folders.library / "_unsorted" / "red.mp4").is_file()


# ------------------------------------------------------------------ CLI

def test_cli_regroup_dry_run_and_real(cfg, con, config_file, capsys):
    p = Path(config_file)
    p.write_text(p.read_text().replace("enabled = false", "enabled = true"))
    seed(con, cfg, "cat", "cat")
    new = add(con, cfg, "_unsorted", "cat", name="fresh.mp4")
    con.close()
    assert main(["-c", str(config_file), "regroup", "--dry-run", "-v"]) == 0
    out = capsys.readouterr().out
    assert "would move 1" in out and "fresh.mp4" in out and "dry run" in out
    assert (cfg.folders.library / "_unsorted" / "fresh.mp4").is_file()
    assert main(["-c", str(config_file), "regroup"]) == 0
    assert "moved 1 file" in capsys.readouterr().out
    assert (cfg.folders.library / "cat" / "fresh.mp4").is_file()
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
    seed(con, cfg, "cat", "cat")
    new = add(con, cfg, "_unsorted", "cat", name="fresh.mp4")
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
    assert (m["file_name"], m["from_folder"], m["to_folder"]) == ("fresh.mp4", "_unsorted", "cat")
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

