"""Manual notes: normalisation, pieces, storage and sidecar, search retriever, API and CLI."""

import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from test_ingest import drop, media  # noqa: F401  (fixtures)
from test_search import Searcher, add_clip, add_video
from test_service import cfg, lib, make_client  # noqa: F401  (fixtures)
from conftest import FakeEmbedder
from videosearch import confirmed, db, embed, notes, search
from videosearch.cli import main
from videosearch.ingest import Ingest
from videosearch.tags import words


@pytest.fixture
def con():
    con = db.connect(":memory:")
    yield con
    con.close()


def qvec(text):
    return FakeEmbedder._vec(text)


# ------------------------------------------------------------------ normalisation and pieces

def test_normalize_collapses_whitespace_and_keeps_lines():
    assert notes.normalize_notes("  Zorblat   quux \t quest  \n\n  second   line ") == \
        "Zorblat quux quest\nsecond line"
    assert notes.normalize_notes(None) == "" and notes.normalize_notes("  \n ") == ""
    with pytest.raises(ValueError):
        notes.normalize_notes("x" * (notes.MAX_CHARS + 1))
    with pytest.raises(ValueError):
        notes.normalize_notes(5)
    assert len(notes.normalize_notes("x" * notes.MAX_CHARS)) == notes.MAX_CHARS


def test_split_sentences_lines_and_semicolons_plus_whole():
    text = "A cat sings zorblat. The quux quest song plays! Where is it from?\nSecond line here; third part now"
    got = notes.split_pieces(text)
    assert got[:5] == ["A cat sings zorblat.", "The quux quest song plays!", "Where is it from?",
                       "Second line here", "third part now"]
    assert got[-1] == " ".join(text.split())                 # the whole note comes last
    assert len(got) == 6


def test_tiny_fragments_merge_into_a_neighbour():
    assert notes.split_pieces("Hi. A cat sings zorblat loudly.") == \
        ["Hi. A cat sings zorblat loudly."]                  # leading fragment joins the next
    got = notes.split_pieces("A cat sings zorblat loudly. Yes.")
    assert got == ["A cat sings zorblat loudly. Yes."]       # trailing fragment joins the previous
    assert notes.split_pieces("Hi.") == ["Hi."]              # one tiny fragment stays (and is the whole)
    got = notes.split_pieces("First long enough part; ok; second long enough part")
    assert got[:2] == ["First long enough part ok", "second long enough part"]


def test_long_pieces_are_cut_at_word_boundaries_and_whole_is_dropped_when_long():
    sentence = " ".join(f"w{i}" for i in range(70))          # one 70-word sentence
    got = notes.split_pieces(sentence)
    assert all(len(p.split()) <= notes.MAX_PIECE_WORDS for p in got)
    assert " ".join(got).split() == sentence.split()          # nothing lost, no word cut
    assert len(got) == 3                                      # 70 words -> 3 chunks; > 60 words: no whole
    short = " ".join(f"w{i}" for i in range(40))
    got = notes.split_pieces(short)
    assert got[-1] == short and len(got) == 3                 # 2 chunks + the whole (40 <= 60)


def test_piece_cap_and_empty():
    text = ". ".join(f"sentence number {i} here" for i in range(40))
    got = notes.split_pieces(text)
    assert len(got) == notes.MAX_PIECES
    assert got[-1] != " ".join(text.split())                  # 40 sentences: too long to add the whole
    assert notes.split_pieces("") == [] and notes.split_pieces(None) == []


def test_word_match_full_partial_and_none():
    q = lambda t: words(t)  # noqa: E731
    ig = search.STOPWORDS
    assert notes.match_words("The zorblat quux quest song", q("a zorblat song"), ig) == (True, True)
    assert notes.match_words("The zorblat song", q("zorblat quux song stuff"), ig) == (False, True)   # 2 of 4
    assert notes.match_words("The zorblat song", q("zorblat quux song stuff plus"), ig) == (False, False)
    assert notes.match_words("zorblat", q("the of"), ig) == (False, False)        # only stop words
    assert notes.match_words("zorblatting quux", q("zorblat quux"), ig) == (False, False)   # whole words only
    assert notes.match_words("The zorblat song", q("zorblat"), ig) == (False, False)      # one word is no word hit
    assert notes.match_words("The zorblat song", q("zorblat dancing"), ig) == (False, False)   # 1 of 2: too few


# ------------------------------------------------------------------ storage

def test_migration_adds_notes_to_v11_database(tmp_path: Path):
    path = tmp_path / "old.db"
    raw = sqlite3.connect(path)
    raw.enable_load_extension(True)
    import sqlite_vec
    sqlite_vec.load(raw)
    for script in db.MIGRATIONS[:11]:
        raw.executescript(script)
    raw.execute("PRAGMA user_version = 11")
    raw.execute("INSERT INTO videos(sha256, path, orig_name, size, mtime) VALUES ('s','/p','n',1,0)")
    raw.commit()
    raw.close()
    con = db.connect(path)
    assert db.schema_version(con) == db.SCHEMA_VERSION >= 12
    assert con.execute("SELECT notes FROM videos").fetchone()[0] is None
    cols = [r[1] for r in con.execute("PRAGMA table_info(note_pieces)")]
    assert cols == ["id", "video_id", "idx", "text", "vec"]
    con.close()


def test_set_get_writes_pieces_and_sidecar(con, tmp_path):
    v = add_video(con, "a.mp4")
    assert notes.get_notes(con, v) == ""
    text = notes.set_notes(con, tmp_path, v, "  A cat sings zorblat.  The quux quest song plays. ")
    assert text == "A cat sings zorblat. The quux quest song plays."
    assert notes.get_notes(con, v) == text
    rows = con.execute("SELECT idx, text, vec FROM note_pieces ORDER BY idx").fetchall()
    assert [r["text"] for r in rows] == ["A cat sings zorblat.", "The quux quest song plays.", text]
    assert [r["idx"] for r in rows] == [0, 1, 2] and all(r["vec"] is None for r in rows)
    side = json.loads((tmp_path / "sha-a.mp4" / "notes.json").read_text(encoding="utf-8"))
    assert side == {"notes": text}
    # clearing removes the pieces and empties the sidecar
    assert notes.set_notes(con, tmp_path, v, "") == ""
    assert con.execute("SELECT COUNT(*) FROM note_pieces").fetchone()[0] == 0
    assert notes.read_sidecar(tmp_path / "sha-a.mp4") == ""
    assert con.execute("SELECT notes FROM videos").fetchone()[0] is None
    assert notes.set_notes(con, tmp_path, 999, "x") is None and notes.get_notes(con, 999) is None
    with pytest.raises(ValueError):
        notes.set_notes(con, tmp_path, v, "x" * 2000)


def test_unchanged_pieces_keep_their_vectors(con, tmp_path):
    v = add_video(con, "a.mp4")
    notes.set_notes(con, tmp_path, v, "A cat sings zorblat. The quux quest song plays.")
    con.execute("UPDATE note_pieces SET vec=? WHERE text='A cat sings zorblat.'",
                (confirmed.to_blob(qvec("x")),))
    notes.set_notes(con, tmp_path, v, "A cat sings zorblat. Another new sentence here.")
    got = {r["text"]: r["vec"] for r in con.execute("SELECT text, vec FROM note_pieces")}
    assert got["A cat sings zorblat."] is not None and got["Another new sentence here."] is None


def test_duplicate_record_reads_and_writes_the_original(con, tmp_path):
    a = add_video(con, "a.mp4")
    c = add_video(con, "c.mp4", status="duplicate", duplicate_of=a)
    notes.set_notes(con, tmp_path, c, "shared note text here")
    assert notes.get_notes(con, a) == notes.get_notes(con, c) == "shared note text here"
    assert con.execute("SELECT COUNT(*) FROM note_pieces WHERE video_id=?", (c,)).fetchone()[0] == 0


def test_restore_from_sidecar_only_fills_empty(con, tmp_path):
    v = add_video(con, "a.mp4")
    folder = tmp_path / "sha-a.mp4"
    folder.mkdir()
    (folder / "notes.json").write_text('{"notes": "  Kept   note about zorblat."}', encoding="utf-8")
    assert notes.restore_from_sidecar(con, v, folder) == "Kept note about zorblat."
    assert notes.get_notes(con, v) == "Kept note about zorblat."
    assert con.execute("SELECT COUNT(*) FROM note_pieces").fetchone()[0] >= 1
    notes.set_notes(con, tmp_path, v, "mine now and here")
    notes.restore_from_sidecar(con, v, folder)
    assert notes.get_notes(con, v) == "mine now and here"
    (folder / "notes.json").write_text("not json", encoding="utf-8")
    assert notes.read_sidecar(folder) == "" and notes.read_sidecar(tmp_path / "none") == ""


def test_notes_survive_reingest_and_database_rebuild(config_file, media, tmp_path):
    from videosearch.config import ensure_folders, load_config
    cfg = load_config(config_file)
    ensure_folders(cfg)
    con = db.connect(cfg.folders.db_path)
    drop(media["red"], cfg.folders.inbox)
    Ingest(cfg, con).run()
    vid = con.execute("SELECT id FROM videos").fetchone()[0]
    notes.set_notes(con, cfg.folders.sidecars, vid, "A zorblat quux quest clip. Made at home.")
    con.execute("DELETE FROM video_stages WHERE video_id=?", (vid,))
    Ingest(cfg, con).backfill("embed")
    assert notes.get_notes(con, vid) == "A zorblat quux quest clip. Made at home."
    con.close()

    fresh = db.connect(tmp_path / "fresh.db")
    drop(media["red"], cfg.folders.inbox)
    Ingest(cfg, fresh).run()
    new_id = fresh.execute("SELECT id FROM videos WHERE duplicate_of IS NULL").fetchone()[0]
    assert notes.get_notes(fresh, new_id) == "A zorblat quux quest clip. Made at home."
    assert fresh.execute("SELECT COUNT(*) FROM note_pieces WHERE vec IS NULL").fetchone()[0] == 3
    fresh.close()


# ------------------------------------------------------------------ search

def noted(con, name, text, n_clips=1, tmp_path=None, **kw):
    v = add_video(con, name, **kw)
    notes.set_notes(con, tmp_path or Path("/nonexistent-sidecars"), v, text) \
        if tmp_path else (con.execute("UPDATE videos SET notes=? WHERE id=?", (text, v)),
                          [con.execute("INSERT INTO note_pieces(video_id, idx, text) VALUES (?, ?, ?)",
                                       (v, i, p)) for i, p in enumerate(notes.split_pieces(text))])
    return v, [add_clip(con, v, i, vec_text=f"unrelated {name} {i}", transcript=f"words {name} {i}")
               for i in range(n_clips)]


def test_meaning_hit_without_shared_words_and_not_cut(con):
    _, (c,) = noted(con, "a.mp4", "red car turning left at the corner")
    other = add_clip(con, add_video(con, "b.mp4"), 0, vec_text="cat singing loudly", transcript="la la")
    s = Searcher(con)
    # same words in another order: cosine 1.0 with the whole-note piece, and a full word hit
    res = s.search("turning left red car at the corner")
    assert res[0].clip_id == c and res[0].ranks["notes"] == 1
    assert res[0].notes == "red car turning left at the corner"
    assert res[0].similarity is not None and s.timings["notes"] >= 0
    assert s.weights["notes"] == s.weights["tag"] == 1.5
    assert other not in [r.clip_id for r in res] or res[0].clip_id == c


def test_meaning_hit_only_via_vectors_and_exempt_from_cutoff(con):
    v, (c,) = noted(con, "a.mp4", "quux quest zorblat theme tune")
    best = add_clip(con, add_video(con, "b.mp4"), 0, vec_text="an unrelated question", transcript="zz")
    s = Searcher(con, min_similarity=0.9)
    # no word in common but the stored vector of a piece is the query's
    con.execute("UPDATE note_pieces SET vec=? WHERE video_id=? AND idx=0",
                (confirmed.to_blob(qvec("an unrelated question")), v))
    res = s.search("an unrelated question")
    assert [r.clip_id for r in res] == [c, best] or [r.clip_id for r in res] == [best, c]
    hit = [r for r in res if r.clip_id == c][0]
    # the cutoff would drop this clip (unrelated vector) but the meaning hit keeps it
    assert hit.ranks["notes"] == 1 and hit.similarity < s.min_similarity
    s.retrievers = frozenset({"vector"})
    assert [r.clip_id for r in s.search("an unrelated question")] == [best]


def test_full_word_hit_beats_partial_and_partial_is_cut(con):
    _, (partial,) = noted(con, "p.mp4", "the zorblat song only on some very long evening ride")
    _, (full,) = noted(con, "f.mp4", "a quux quest zorblat song story")
    add_clip(con, add_video(con, "b.mp4"), 0, vec_text="zorblat quux song", transcript="zz")
    s = Searcher(con, min_similarity=0.9)
    res = s.search("zorblat quux song", all_matches=True)
    ranks = {r.clip_id: r.ranks["notes"] for r in res if r.ranks["notes"]}
    assert ranks == {full: 1, partial: 2}                      # 2 of 3 words: partial
    kept = s.search("zorblat quux song")
    assert full in [r.clip_id for r in kept] and partial not in [r.clip_id for r in kept]
    assert s.hidden >= 1


def test_ranking_by_cosine_among_meaning_hits_and_one_rank_per_video(con):
    v1, c1 = noted(con, "a.mp4", "red car turning", n_clips=3)
    v2, (c2,) = noted(con, "b.mp4", "car turning red")          # same words: cosine 1.0, full hit
    v3, (c3,) = noted(con, "c.mp4", "red car turning slowly")   # not full: query words are all in it, so full too
    s = Searcher(con)
    res = s.search("red car turning", all_matches=True)
    by_video = {r.video_id: r for r in res}
    ranks = {vid: by_video[vid].ranks["notes"] for vid in (v1, v2, v3)}
    assert sorted(ranks.values()) == [1, 2, 3]
    r1 = by_video[v1]
    assert [r1.ranks["notes"]] + [m.ranks["notes"] for m in r1.more_matches] == [ranks[v1]] * 3
    # all three are full word hits; the exact-vector one (cosine 1.0) leads
    assert ranks[v1] == 1 or ranks[v2] == 1
    assert ranks[v3] == 3


def test_lazy_embedding_saves_vectors_once(con):
    v, _ = noted(con, "a.mp4", "A cat sings zorblat. The quux quest song plays.")
    calls = []

    class Counting(Searcher):
        def _embed_query(self, query):
            calls.append(query)
            return super()._embed_query(query)

    s = Counting(con)
    s.search("anything at all")
    pieces = con.execute("SELECT text, vec FROM note_pieces ORDER BY idx").fetchall()
    assert all(confirmed.from_blob(r["vec"], embed.DIMS) is not None for r in pieces)
    assert sorted(set(calls)) == sorted(["anything at all"] + [r["text"] for r in pieces])
    n = len(calls)
    s2 = Counting(con)
    s2.search("anything at all")
    assert calls[n:] == ["anything at all"]                  # stored vectors are reused


def test_no_model_falls_back_to_words(con):
    _, (c,) = noted(con, "a.mp4", "a zorblat clip")
    s = Searcher(con)
    orig = s._query_vector

    def flaky(q):
        if q == "a zorblat clip":
            raise RuntimeError("no model")
        return orig(q)
    s._query_vector = flaky
    res = s.search("zorblat clip", all_matches=True)
    assert [r.clip_id for r in res if r.ranks["notes"]] == [c]


def test_hidden_filtered_and_switched_off(con):
    noted(con, "p.mp4", "zorblat text here", status="pending")
    noted(con, "de.mp4", "zorblat text here", speech="de")
    s = Searcher(con)
    assert [r.file_name for r in s.search("zorblat text", all_matches=True)] == ["de.mp4"]
    assert [r.file_name for r in s.search("zorblat text", lang="de")] == ["de.mp4"]
    assert s.search("zorblat text", lang="fr", all_matches=True) == []
    s.retrievers = frozenset({"vector"})
    assert all(r.ranks["notes"] is None for r in s.search("zorblat text", all_matches=True))


def test_note_similarities_helper(con):
    v, _ = noted(con, "a.mp4", "red car turning. Quux quest zorblat theme.")
    s = Searcher(con)
    got = s.note_similarities("red car turning.", v)
    assert [t for t, _ in got][0] == "red car turning."
    assert got[0][1] == pytest.approx(1.0, abs=1e-5)
    assert all(-1.001 <= x <= 1.001 for _, x in got)
    assert s.note_similarities("x", 9999) == []
    assert 0 < notes.MIN_SIM < 1


# ------------------------------------------------------------------ API

def test_api_get_put_notes_and_search_result(cfg, lib):
    client, _ = make_client(cfg)
    assert client.get(f"/api/videos/{lib.a}/notes").json() == {"video_id": lib.a, "notes": ""}
    r = client.put(f"/api/videos/{lib.a}/notes", json={"notes": "  The   zorblat song\n\nof the quux quest. "})
    assert r.status_code == 200 and r.json()["notes"] == "The zorblat song\nof the quux quest."
    assert client.get(f"/api/videos/{lib.copy}/notes").json()["notes"] == "The zorblat song\nof the quux quest."
    assert (cfg.folders.sidecars / "sha-a.mp4" / "notes.json").is_file()

    res = client.get("/api/search", params={"q": "zorblat quux"}).json()
    top = res["results"][0]
    assert top["video_id"] == lib.a and top["notes"] == "The zorblat song\nof the quux quest."
    assert top["ranks"]["notes"] == 1 and "notes" in res["timings_ms"]
    assert res["weights"]["notes"] == 1.5

    assert client.put(f"/api/videos/{lib.a}/notes", json={"notes": ""}).json()["notes"] == ""
    assert client.get(f"/api/videos/{lib.a}/notes").json()["notes"] == ""


def test_api_notes_errors_and_guard(cfg, lib):
    client, _ = make_client(cfg)
    assert client.get("/api/videos/9999/notes").status_code == 404
    assert client.put("/api/videos/9999/notes", json={"notes": "x"}).status_code == 404
    assert client.put(f"/api/videos/{lib.a}/notes", json={"notes": "x" * 1001}).status_code == 422
    assert client.put(f"/api/videos/{lib.a}/notes", json={"nope": 1}).status_code == 422
    assert client.put(f"/api/videos/{lib.a}/notes", json={"notes": 5}).status_code == 422
    r = client.put(f"/api/videos/{lib.a}/notes", json={"notes": "x"},
                   headers={"Origin": "http://evil.example"})
    assert r.status_code == 403
    r = client.put(f"/api/videos/{lib.a}/notes", json={"notes": "x"},
                   headers={"Host": "evil.example"})
    assert r.status_code in (400, 403)
    assert client.get(f"/api/videos/{lib.a}/notes").json()["notes"] == ""


def test_manage_lists_carry_notes(cfg, lib):
    client, _ = make_client(cfg)
    client.put(f"/api/videos/{lib.a}/notes", json={"notes": "shared note text"})
    groups = client.get("/api/duplicates").json()["groups"]
    assert groups[0]["original"]["notes"] == "shared note text"
    assert groups[0]["copies"][0]["notes"] == "shared note text"


# ------------------------------------------------------------------ CLI

def test_cli_notes(cfg, lib, config_file, capsys):
    base = ["-c", str(config_file), "notes"]
    assert main([*base, "a.mp4"]) == 0
    assert capsys.readouterr().out.strip() == "(no notes)"
    assert main([*base, "a.mp4", "--set", "  The zorblat   song. "]) == 0
    assert capsys.readouterr().out.strip() == "The zorblat song."
    assert main([*base, str(lib.a)]) == 0
    assert capsys.readouterr().out.strip() == "The zorblat song."
    assert main([*base, "a.mp4", "--clear"]) == 0
    assert capsys.readouterr().out.strip() == "(no notes)"
    con = db.connect(cfg.folders.db_path)
    assert notes.get_notes(con, lib.a) == ""
    con.close()
    assert main([*base, "a.mp4", "--set", "x" * 2000]) == 2


def test_cli_notes_unknown_and_ambiguous(cfg, lib, config_file, capsys):
    assert main(["-c", str(config_file), "notes", "nothere.mp4"]) == 2
    assert "no video" in capsys.readouterr().err
    con = db.connect(cfg.folders.db_path)
    add_video(con, "a.mp4", path="/lib/sub/a.mp4")
    con.close()
    assert main(["-c", str(config_file), "notes", "a.mp4"]) == 2
    assert "use an id" in capsys.readouterr().err
