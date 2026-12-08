import json

import numpy as np
import pytest

from videosearch import db, eval as ev
from videosearch.cli import main
from videosearch.config import ensure_folders, load_config
from videosearch.search import Searcher
from test_search import add_clip, add_video


@pytest.fixture
def con():
    con = db.connect(":memory:")
    yield con
    con.close()


def test_parse_file():
    text = ("# comment\n\n"
            "a red car | Car One ; car2\n"
            "spoken: he says hello | greet\n"
            "Spoken : again | x\n"
            "note: not a type | y\n"
            "no bar here\n"
            "empty expected |  \n"
            " | only expected\n"
            "a | b | c\n")
    qs, errs = ev.parse_queries(text)
    assert [(q.line, q.text, q.type, q.patterns) for q in qs] == [
        (3, "a red car", "descriptive", ["Car One", "car2"]),
        (4, "he says hello", "spoken", ["greet"]),
        (5, "again", "spoken", ["x"]),
        (6, "note: not a type", "descriptive", ["y"]),
        (10, "a | b", "descriptive", ["c"])]
    assert [e.line for e in errs] == [7, 8, 9]
    assert str(errs[0]).startswith("line 7:")


def test_normalize_ignores_case_quotes_punctuation():
    assert ev.normalize("“You’re sticks not!”") == "youre sticks not"
    assert ev.normalize('"You\'re sticks') == "youre sticks"
    assert ev.normalize("-_2Em") == "2em"
    assert ev.normalize("ＡＢＣ") == "abc"          # NFKC
    assert ev.normalize("video0 (13)") == "video0 13"


def library(con):
    a = add_video(con, "“You’re sticks not touching”.mp4")
    b = add_video(con, "-_2Em2Mfo.mp4")
    c = add_video(con, "clip one.mp4")
    d = add_video(con, "clip two.mp4")
    dup = add_video(con, "copy of one.mp4", duplicate_of=c)
    add_video(con, "pending.mp4", status="pending")
    return a, b, c, d, dup


def test_resolve(con):
    a, b, c, d, dup = library(con)
    text = ("q1 | \"You're sticks\n"      # curly vs straight quotes, leading quote
            "q2 | -_2em\n"                 # leading dash
            "q3 | CLIP\n"                  # two videos: ambiguous
            "q4 | nothing like this\n"     # no match
            "q5 | clip one ; 2em\n"        # alternatives
            "q6 | copy of one\n"           # a copy resolves to its original
            "q7 | pending\n"               # not searchable
            "q8 | ...\n")                  # nothing left to match
    qs, perrs = ev.parse_queries(text)
    good, errs = ev.resolve(qs, ev.load_videos(con))
    assert perrs == []
    by = {q.line: q for q in good}
    assert by[1].expected == {a} and by[2].expected == {b}
    assert by[5].expected == {c, b}
    assert by[6].expected == {c}
    assert {e.line for e in errs} == {3, 4, 7, 8}
    assert "2 different videos" in next(str(e) for e in errs if e.line == 3)
    assert "matches no video" in next(str(e) for e in errs if e.line == 4)


def test_load_query_file(con, tmp_path):
    library(con)
    f = tmp_path / "q.txt"
    f.write_text("# x\nfoo | clip one\nbar | nope\nbaz\n", encoding="utf-8")
    good, errs = ev.load_query_file(f, con)
    assert [q.line for q in good] == [2] and [e.line for e in errs] == [3, 4]


def test_metrics_on_hand_made_results():
    def r(rank, sim=0.5, survives=True, shown=3, correct=1):
        return ev.QueryResult(1, "q", "descriptive", ["x"], rank, sim if rank else None, survives,
                              shown, correct, shown - correct, "t")
    rs = [r(1), r(2), r(7), r(None, survives=False, shown=0, correct=0), r(12, shown=2, correct=0)]
    s = ev.summarize(rs)
    assert s["n"] == 5
    assert s["recall@1"] == pytest.approx(1 / 5)
    assert s["recall@5"] == pytest.approx(2 / 5)
    assert s["recall@10"] == pytest.approx(3 / 5)
    assert s["mrr"] == pytest.approx((1 + 1 / 2 + 1 / 7 + 0 + 1 / 12) / 5)
    assert s["found"] == pytest.approx(4 / 5) and s["survives"] == pytest.approx(4 / 5)
    assert s["precision_shown"] == pytest.approx(3 / 11)          # 3 correct of 11 shown
    assert s["mean_wrong_shown"] == pytest.approx((2 + 2 + 0 + 2 + 2) / 5)
    by_type = ev.summarize_all(rs[:2] + [ev.QueryResult(2, "q", "spoken", ["x"], 1, 0.4, True, 1, 1, 0, "t")])
    assert set(by_type) == {"all", "descriptive", "spoken"} and by_type["spoken"]["recall@1"] == 1


@pytest.fixture
def searcher_library(con):
    v1, v2, v3 = (add_video(con, n) for n in ("alpha.mp4", "beta.mp4", "gamma.mp4"))
    add_clip(con, v1, 0, transcript="zebra crossing the street", caption="striped animal")
    add_clip(con, v2, 0, transcript="ocean waves at night")
    add_clip(con, v3, 0, transcript="mountain snow falling")
    return v1, v2, v3


def test_run_variants(con, searcher_library, fake_embedder):
    v1, v2, v3 = searcher_library
    s = Searcher(con)
    q = ev.EvalQuery(1, "zebra crossing the street", "descriptive", ["alpha"], {v1}, ["alpha.mp4"])
    q2 = ev.EvalQuery(2, "ocean waves", "spoken", ["beta"], {v2}, ["beta.mp4"])
    calls = []
    orig = fake_embedder.embed_query
    fake_embedder.embed_query = lambda t: (calls.append(t), orig(t))[1]
    report = ev.run(s, [q, q2], [ev.VARIANTS[n] for n in ev.DEFAULT_VARIANTS])
    assert set(report) == {"default", "vector", "hybrid", "keyword", "hybrid_equal"}
    assert ev.DEFAULT_VARIANTS[0] == "default"                 # the per-query table is for the first
    assert len(calls) == 2                                     # model queried once per query text
    assert s.query_cache is None and s.retrievers == {"vector", "keyword", "subject", "action", "names", "tag", "notes", "confirmed"} and s.matrix_override is None
    for name in ("default", "hybrid", "vector", "keyword"):
        assert report[name]["summary"]["all"]["recall@1"] == 1.0
    assert report["keyword"]["queries"][0]["similarity"] is None
    assert report["vector"]["queries"][0]["similarity"] == pytest.approx(0.82, abs=0.1)
    assert s.weights["keyword"] == 0.5 and s.keyword_mode == "quoted"   # restored


def test_default_variant_mirrors_the_search_defaults(con, searcher_library):
    v1, v2, v3 = searcher_library
    s = Searcher(con)                                         # the defaults: keyword only for quotes
    assert s.keyword_mode == "quoted"
    plain = ev.EvalQuery(1, "zebra crossing the street", "descriptive", ["alpha"], {v1}, ["alpha.mp4"])
    quoted = ev.EvalQuery(2, '"ocean waves"', "spoken", ["beta"], {v2}, ["beta.mp4"])
    d = ev.VARIANTS["default"]
    assert d.keyword_mode is None and d.retrievers == {"vector", "keyword"}   # nothing overridden

    def keyword_ranks(variant, query):
        with ev.applied(s, ev.VARIANTS[variant]):
            return [r.ranks["keyword"] for r in s.search(query.text, limit=10, all_matches=True)]

    assert all(k is None for k in keyword_ranks("default", plain))          # vector only
    assert 1 in keyword_ranks("default", quoted)                            # the phrase brings it in
    assert 1 in keyword_ranks("hybrid", plain)                              # hybrid: every query
    assert all(k is None for k in keyword_ranks("vector", quoted))
    assert 1 in keyword_ranks("keyword", plain)                             # keyword-only works in any mode
    assert s.keyword_mode == "quoted"                                       # restored
    # without quotes `default` is the same ranking as `vector`
    report = ev.run(s, [plain], [ev.VARIANTS["default"], ev.VARIANTS["vector"]])
    assert report["default"]["queries"][0]["rank"] == report["vector"]["queries"][0]["rank"] == 1
    assert report["default"]["queries"][0]["similarity"] == report["vector"]["queries"][0]["similarity"]


def test_variant_hook_matrix_and_rerank(con, searcher_library):
    v1, v2, v3 = searcher_library
    s = Searcher(con)
    q = ev.EvalQuery(1, "zebra crossing the street", "descriptive", ["alpha"], {v1}, ["alpha.mp4"])
    reversed_rows = lambda query, rows: list(reversed(rows))
    zero = ev.Variant("zeros", retrievers=frozenset({"vector"}),
                      matrix=lambda se: np.zeros_like(se._matrix))
    rr = ev.Variant("reversed", retrievers=frozenset({"vector"}), rerank=reversed_rows)
    report = ev.run(s, [q], [zero, rr])
    assert report["zeros"]["queries"][0]["similarity"] == 0.0
    assert report["reversed"]["queries"][0]["rank"] == 3


def test_cutoff_measures(con, searcher_library):
    v1, v2, v3 = searcher_library
    s = Searcher(con, min_similarity=0.5)
    q = ev.EvalQuery(1, "zebra crossing the street", "descriptive", ["alpha"], {v1}, ["alpha.mp4"])
    with ev.applied(s, ev.VARIANTS["vector"]):
        r = ev.measure(s, q)
    assert r.rank == 1 and r.survives and r.shown == 1 and r.wrong_shown == 0
    q_bad = ev.EvalQuery(2, "ocean waves at night", "descriptive", ["alpha"], {v1}, ["alpha.mp4"])
    with ev.applied(s, ev.VARIANTS["vector"]):
        r = ev.measure(s, q_bad)
    assert r.rank == 2 and not r.survives and r.shown == 1 and r.wrong_shown == 1


def test_cli_eval_and_json(config_file, tmp_path, capsys):
    cfg = load_config(config_file)
    ensure_folders(cfg)
    con = db.connect(cfg.folders.db_path)
    for n, t in (("alpha.mp4", "zebra crossing"), ("beta.mp4", "ocean waves")):
        add_clip(con, add_video(con, n), 0, transcript=t)
    con.close()
    f = tmp_path / "q.txt"
    f.write_text("zebra crossing | alpha\nspoken: ocean waves | beta\nbroken | nonexistent\n",
                 encoding="utf-8")
    out = tmp_path / "out.json"
    assert main(["-c", str(config_file), "eval", str(f), "--variants", "default", "hybrid",
                 "--json", str(out)]) == 0
    cap = capsys.readouterr()
    assert "line 3" in cap.err and "matches no video" in cap.err
    assert "hybrid" in cap.out and "default" in cap.out and "keyword " not in cap.out.split("Per query")[0]
    assert "alpha.mp4" in cap.out
    data = json.loads(out.read_text(encoding="utf-8"))
    assert set(data["variants"]) == {"default", "hybrid"} and data["skipped"][0]["line"] == 3
    assert data["variants"]["hybrid"]["summary"]["spoken"]["n"] == 1
    assert main(["-c", str(config_file), "eval", str(f), "--variants", "nope"]) == 2


def test_example_file_parses():
    from pathlib import Path
    text = (Path(__file__).parent.parent / "eval" / "queries.example.txt").read_text(encoding="utf-8")
    qs, errs = ev.parse_queries(text)
    assert errs == [] and {q.type for q in qs} == {"descriptive", "spoken", "text", "exact"}
