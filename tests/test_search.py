import json
from pathlib import Path

import pytest

from videosearch import db, embed, search
from videosearch.cli import main
from videosearch.config import ConfigError, ensure_folders, load_config
from videosearch.search import Searcher as _Searcher
from conftest import FakeEmbedder


class Searcher(_Searcher):
    """Most tests exercise the keyword retriever, so it is on for every query here; the
    tests of the default ("quoted") use `_Searcher` directly."""

    def __init__(self, *args, keyword_mode="always", **kwargs):
        super().__init__(*args, keyword_mode=keyword_mode, **kwargs)


def add_video(con, name, speech="en", text=None, status="done", duplicate_of=None, path=None):
    return con.execute(
        "INSERT INTO videos(sha256, path, orig_name, size, mtime, status, speech_lang, text_lang, "
        "duplicate_of) VALUES (?, ?, ?, 1, 0, ?, ?, ?, ?)",
        (f"sha-{name}", path or f"/lib/{name}", name, status, speech, text, duplicate_of)).lastrowid


def add_clip(con, vid, idx=0, vec_text=None, start=0.0, end=10.0, **text):
    """A clip with FTS text and a vector made from `vec_text` (default: its own text)."""
    cid = con.execute(
        "INSERT INTO clips(video_id, idx, start_s, end_s, transcript, ocr_text, caption, thumb_path) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (vid, idx, start, end, text.get("transcript"), text.get("ocr_text"), text.get("caption"),
         f"thumbs/{idx}.jpg")).lastrowid
    own = " ".join(v for v in text.values() if v)
    embed.store_vectors(con, [cid], FakeEmbedder._vec(vec_text if vec_text is not None else own)[None])
    return cid


@pytest.fixture
def con():
    con = db.connect(":memory:")
    yield con
    con.close()


def ids(results):
    return [r.clip_id for r in results]


# ------------------------------------------------------------------ query building

def test_query_terms_and_expression():
    assert search.query_terms('red "big dog" -x') == ["big dog", "red", "-x"]
    assert search.query_terms('x " y') == ["x", "y"]
    assert search.query_terms('* : ( ) - "" "') == []
    assert search.query_terms("a cat on the roof") == ["cat", "roof"]
    assert search.query_terms("the") == ["the"]            # nothing else left: keep it
    assert search.query_terms('"the end" of it') == ["the end"]  # phrases are kept whole
    assert search.match_expression(['say "hi"', "dog"]) == '"say ""hi""" OR "dog"'
    assert search.match_expression(["ab", "abc"], min_chars=3) == '"abc"'
    assert search.match_expression([], 1) is None


# ------------------------------------------------------------------ retrievers

def test_vector_only_hit(con):
    v = add_video(con, "a.mp4")
    target = add_clip(con, v, 0, vec_text="zebra crossing street", transcript="nothing relevant")
    add_clip(con, v, 1, vec_text="ocean waves", transcript="other words")
    add_clip(con, add_video(con, "b.mp4"), 0, vec_text="mountain snow", transcript="more words")
    res = Searcher(con).search("zebra crossing street")
    assert res[0].clip_id == target
    assert res[0].ranks["vector"] == 1 and res[0].ranks["keyword"] is None
    assert res[0].snippet == "nothing relevant" and not res[0].snippet_is_match


def test_keyword_only_exact_string_with_highlight(con):
    v = add_video(con, "a.mp4")
    target = add_clip(con, v, 0, vec_text="unrelated visuals",
                      transcript="the code is ZORBLAT-7731 for sure")
    add_clip(con, add_video(con, "b.mp4"), 0, vec_text="more", transcript="plain talk")
    res = Searcher(con).search("zorblat-7731")
    assert res[0].clip_id == target
    assert res[0].ranks["keyword"] == 1 and res[0].snippet_is_match
    assert "«ZORBLAT-7731»" in res[0].snippet


def test_keyword_search_finds_a_clip_by_a_word_only_in_heard(con):
    cid = add_clip(con, add_video(con, "a.mp4"), 0, vec_text="visuals", transcript="plain words")
    con.execute("UPDATE clips SET heard='zorblat quux' WHERE id=?", (cid,))
    add_clip(con, add_video(con, "b.mp4"), 0, vec_text="more", transcript="other words")
    found = Searcher(con).search("zorblat")
    assert ids(found)[0] == cid
    assert found[0].ranks["keyword"] == 1 and found[0].snippet_is_match
    assert "«zorblat»" in found[0].snippet


def test_file_name_is_searchable(con):
    cid = add_clip(con, add_video(con, "holiday_beach_2020.mp4"), 0, vec_text="x", transcript="y")
    add_clip(con, add_video(con, "other.mp4"), 0, vec_text="z", transcript="w")
    assert Searcher(con).search("beach")[0].clip_id == cid


def test_cjk_substring_through_trigram(con):
    cid = add_clip(con, add_video(con, "a.mp4", speech="ja"), 0, vec_text="q", ocr_text="今日は会議があります")
    add_clip(con, add_video(con, "b.mp4"), 0, vec_text="r", ocr_text="something else")
    res = Searcher(con).search("会議が")
    assert res[0].clip_id == cid
    assert res[0].ranks["trigram"] == 1 and res[0].ranks["word"] is None
    assert "«会議が»" in res[0].snippet
    # two characters: below the trigram minimum, no keyword hit and no error
    assert Searcher(con).search("会議", all_matches=True)[0].ranks["keyword"] is None


def test_or_semantics_partial_matches_rank_by_bm25(con):
    # 3 terms: a hit must cover at least 2 of them; BM25 orders the hits that pass
    both = add_clip(con, add_video(con, "a.mp4"), 0, vec_text="a", transcript="red balloon over the town")
    two = add_clip(con, add_video(con, "b.mp4"), 0, vec_text="b", transcript="a red balloon")
    one = add_clip(con, add_video(con, "c.mp4"), 0, vec_text="c", transcript="a red scarf")
    res = Searcher(con).search("red balloon town", all_matches=True)
    assert {both, two, one} <= set(ids(res))
    by = {r.clip_id: r for r in res}
    assert by[both].ranks["word"] == 1 and by[two].ranks["word"] == 2
    assert by[one].ranks["word"] is None          # one of three terms: below the gate


def test_quoted_phrase_matches_as_phrase(con):
    exact = add_clip(con, add_video(con, "a.mp4"), 0, vec_text="a", transcript="please go home now")
    scattered = add_clip(con, add_video(con, "b.mp4"), 0, vec_text="b", transcript="home is where you go")
    s = Searcher(con)
    r = {x.clip_id: x for x in s.search('"go home"', all_matches=True)}
    assert r[exact].ranks["word"] == 1 and r[scattered].ranks["word"] is None


@pytest.mark.parametrize("q", ['"', '""', "*", "AND", "OR", "NOT", "-", "a -b", ":", "(", ")", "(a OR",
                               "col:val", 'say "hi', "NEAR(a b)", "^start", "a AND", "\\", "'", "%", ";--"])
def test_hostile_queries_never_fail(con, q):
    add_clip(con, add_video(con, "a.mp4"), 0, transcript="and or not a b col val say hi start")
    Searcher(con).search(q)  # must not raise


def test_empty_query_returns_nothing(con):
    add_clip(con, add_video(con, "a.mp4"), 0, transcript="words")
    s = Searcher(con)
    assert s.search("") == [] and s.search("   ") == []


def test_operator_words_are_plain_words(con):
    cid = add_clip(con, add_video(con, "a.mp4"), 0, vec_text="v", transcript="salt AND pepper")
    add_clip(con, add_video(con, "b.mp4"), 0, vec_text="w", transcript="nothing")
    assert Searcher(con).search("AND")[0].clip_id == cid


# ------------------------------------------------------------------ merging and grouping

def test_rrf_scores_weights_and_order(con):
    s = Searcher(con)
    rows = s._merge([1, 2, 3], [3, 4], [])
    by = {r.clip_id: r for r in rows}
    assert s.weights == {"vector": 1.0, "keyword": 0.5, "subject": 0.2, "action": 0.1, "names": 0.4, "name_query": 1.5, "tag": 1.5, "notes": 1.5, "confirmed": 2.0}   # meaning first, words as a boost
    assert by[3].score == pytest.approx(1 / 63 + 0.5 / 61)        # in both lists
    assert by[1].score == pytest.approx(1 / 61)
    assert by[4].score == pytest.approx(0.5 / 62)                 # keyword rank 2
    assert [r.clip_id for r in rows] == [3, 1, 2, 4]              # a strong word match boosts
    assert by[3].ranks == {"vector": 3, "keyword": 1, "word": 1, "trigram": None, "subject": None, "action": None, "names": None, "tag": None, "notes": None, "confirmed": None}

    s.weights = {"vector": 1.0, "keyword": 1.0}
    assert {r.clip_id: r.score for r in s._merge([1, 2, 3], [3, 4], [])}[3] == pytest.approx(1 / 63 + 1 / 61)
    s.weights = {"vector": 1.0, "keyword": 0.0}
    assert [r.clip_id for r in s._merge([1, 2], [2], [])][:2] == [1, 2]
    s.weights = {"vector": 0.0, "keyword": 1.0}
    assert s._merge([1, 2], [2], [])[0].clip_id == 2


def test_keyword_rank_is_best_of_word_and_trigram(con):
    rows = Searcher(con)._merge([], [5, 6], [6, 5, 7])
    by = {r.clip_id: r for r in rows}
    assert by[5].ranks["keyword"] == 1 and by[6].ranks["keyword"] == 2 and by[7].ranks["keyword"] == 3
    assert by[6].ranks["trigram"] == 1 and by[6].ranks["word"] == 2


def test_hybrid_agreement_beats_single_retriever(con):
    both = add_clip(con, add_video(con, "a.mp4"), 0, vec_text="red balloon", transcript="a red balloon")
    only_vec = add_clip(con, add_video(con, "b.mp4"), 0, vec_text="red balloon", transcript="plain")
    only_kw = add_clip(con, add_video(con, "c.mp4"), 0, vec_text="unrelated", transcript="red balloon")
    res = Searcher(con).search("red balloon")
    assert ids(res)[0] == both
    assert set(ids(res)) == {both, only_vec, only_kw}


def test_grouping_by_video_with_more_matches(con):
    v = add_video(con, "long.mp4")
    c0 = add_clip(con, v, 0, vec_text="a", transcript="sunset over water", start=0, end=20)
    c1 = add_clip(con, v, 1, vec_text="b", transcript="sunset over lake", start=20, end=40)
    add_clip(con, v, 2, vec_text="c", transcript="nothing", start=40, end=60)
    other = add_clip(con, add_video(con, "short.mp4"), 0, vec_text="d", transcript="a sunset over the water")
    res = Searcher(con).search("sunset over water")
    assert len(res) == 2 and len({r.video_id for r in res}) == 2
    top = res[0]
    assert top.clip_id == c0 and (top.start, top.end) == (0, 20)
    assert top.more_total >= 1 and c1 in [m.clip_id for m in top.more_matches]
    assert other in ids(res)
    assert len(Searcher(con).search("sunset", limit=1)) == 1


def test_result_fields(con, tmp_path):
    v = add_video(con, "orig.mp4", speech="en", text="ja", path="/lib/renamed (2).mp4")
    add_clip(con, v, 0, transcript="hello zorblat", caption="a red square", start=3.5, end=9)
    r = Searcher(con, sidecars=tmp_path / "sc").search("zorblat")[0]
    assert r.file_name == "renamed (2).mp4" and r.path == "/lib/renamed (2).mp4"
    assert (r.start, r.end, r.caption) == (3.5, 9, "a red square")
    assert (r.speech_lang, r.text_lang) == ("en", "ja")
    assert r.thumbnail == str(tmp_path / "sc" / "sha-orig.mp4" / "thumbs/0.jpg")
    assert r.score > 0 and not r.has_duplicates
    json.dumps(r.to_dict())  # serialisable


def test_long_snippet_is_cut(con):
    add_clip(con, add_video(con, "a.mp4"), 0, vec_text="q", transcript="word " * 200)
    r = Searcher(con).search("q")[0]
    assert not r.snippet_is_match and len(r.snippet) <= search.SNIPPET_CHARS + 1


# ------------------------------------------------------------------ keyword gate and cutoff

def test_one_word_keyword_hit_gets_no_credit_regression(con):
    """The semantic match shares no words with the query; an unrelated clip shares one."""
    q = "guys going crazy about a store promotion in japanese"
    semantic = add_clip(con, add_video(con, "s.mp4"), 0, vec_text=q, transcript="completely different words")
    noise = add_clip(con, add_video(con, "n.mp4"), 0, vec_text="ocean waves", transcript="hello guys welcome")
    s = Searcher(con)
    res = s.search(q, all_matches=True)
    assert ids(res) == [semantic, noise]
    assert res[1].ranks["keyword"] is None and res[1].ranks["word"] is None
    assert res[0].similarity == pytest.approx(1.0, abs=1e-3)
    assert ids(s.search(q)) == [semantic]                  # and the cutoff hides it by default


def test_coverage_rule_by_query_length():
    assert [search.required_coverage(n) for n in (1, 2, 3, 4, 5, 7)] == [1, 2, 2, 2, 3, 4]


def test_short_exact_query_needs_all_terms(con):
    full = add_clip(con, add_video(con, "a.mp4"), 0, vec_text="a", transcript="ask Jane Doe about it")
    half = add_clip(con, add_video(con, "b.mp4"), 0, vec_text="b", transcript="Jane went home")
    res = {r.clip_id: r for r in Searcher(con).search("jane doe", all_matches=True)}
    assert res[full].ranks["keyword"] == 1
    assert res[half].ranks["keyword"] is None             # one of two terms: below the gate
    assert [r.clip_id for r in Searcher(con).search("jane doe")] == [full]


def test_terms_can_be_found_in_different_columns(con):
    cid = add_clip(con, add_video(con, "a.mp4"), 0, vec_text="a", transcript="red balloon", caption="a town square")
    res = Searcher(con).search("red town")
    assert ids(res) == [cid] and res[0].ranks["keyword"] == 1


def test_quoted_phrase_counts_alone(con):
    q = 'a very long query with many words "go home"'
    hit = add_clip(con, add_video(con, "a.mp4"), 0, vec_text="a", transcript="please go home now")
    miss = add_clip(con, add_video(con, "b.mp4"), 0, vec_text="b", transcript="a very long")
    res = {r.clip_id: r for r in Searcher(con).search(q, all_matches=True)}
    assert res[hit].ranks["keyword"] == 1                 # the phrase alone passes the gate
    assert res[miss].ranks["keyword"] is None             # 2 of 6 terms is below half


def test_trigram_coverage_for_cjk(con):
    both = add_clip(con, add_video(con, "a.mp4", speech="ja"), 0, vec_text="q", ocr_text="今日は会議があります 明日は休みです")
    one = add_clip(con, add_video(con, "b.mp4", speech="ja"), 0, vec_text="r", ocr_text="会議だけ")
    res = {r.clip_id: r for r in Searcher(con).search("会議が 休みです", all_matches=True)}
    assert res[both].ranks["trigram"] is not None and res[both].ranks["keyword"] == 1
    assert res[one].ranks["keyword"] is None
    # a single CJK term still works as before
    assert ids(Searcher(con).search("会議が")) == [both]


def _cos_library(con):
    """Clips whose cosine to the query "q0" is ~1 (best), ~0.7 and ~0 by construction."""
    best = add_clip(con, add_video(con, "a.mp4"), 0, vec_text="q0", transcript="aaa")
    mid = add_clip(con, add_video(con, "b.mp4"), 0, vec_text="q0 x1", transcript="bbb")
    far = add_clip(con, add_video(con, "c.mp4"), 0, vec_text="y1", transcript="ccc")
    return best, mid, far


def test_cutoff_absolute_floor(con):
    best, mid, far = _cos_library(con)
    s = Searcher(con, margin=10.0)                          # margin out of the way
    assert ids(s.search("q0")) == [best, mid]
    assert s.hidden == 1
    s.min_similarity = 0.9
    assert ids(s.search("q0")) == [best]


def test_cutoff_margin_below_best(con):
    best, mid, far = _cos_library(con)
    s = Searcher(con, min_similarity=-1.0, margin=0.1)      # floor out of the way
    assert ids(s.search("q0")) == [best]
    s.margin = 0.5
    assert ids(s.search("q0")) == [best, mid]
    s.margin = 5.0
    assert set(ids(s.search("q0"))) == {best, mid, far}


def test_keyword_hit_is_exempt_from_cutoff(con):
    add_clip(con, add_video(con, "a.mp4"), 0, vec_text="q0", transcript="aaa")
    kw = add_clip(con, add_video(con, "b.mp4"), 0, vec_text="y1", transcript="the q0 word")
    res = Searcher(con).search("q0")
    assert kw in ids(res) and {r.clip_id: r for r in res}[kw].similarity < 0.3


def test_all_disables_cutoff_and_nothing_good_is_empty(con):
    best, mid, far = _cos_library(con)
    s = Searcher(con)
    assert s.search("zzz unrelated query") == [] and s.hidden == 3
    assert set(ids(s.search("zzz unrelated query", all_matches=True))) == {best, mid, far}
    assert s.hidden == 0


def test_similarity_is_exposed(con):
    best, mid, _ = _cos_library(con)
    res = Searcher(con, margin=1.0).search("q0")
    assert res[0].similarity == pytest.approx(1.0, abs=1e-3)
    assert 0.3 < res[1].similarity < res[0].similarity
    assert res[0].to_dict()["similarity"] == res[0].similarity


def test_config_defaults_and_searcher_from_config(config_file):
    cfg = load_config(config_file)
    s = Searcher.from_config(cfg, device="cpu")
    assert (s.min_similarity, s.margin, s.weights) == (0.30, 0.12, {"vector": 1.0, "keyword": 0.5, "subject": 0.2, "action": 0.1, "names": 0.4, "name_query": 1.5, "tag": 1.5, "notes": 1.5, "confirmed": 2.0})
    assert cfg.search.keyword_mode == "quoted" and s.keyword_mode == "quoted"   # meaning first


def test_keyword_mode_from_config(tmp_path, config_file):
    text = config_file.read_text()
    for mode in ("always", "never"):
        path = tmp_path / f"{mode}.toml"
        path.write_text(text + f'\n[search]\nkeyword_mode = "{mode}"\n')
        assert Searcher.from_config(load_config(path), device="cpu").keyword_mode == mode
    bad = tmp_path / "bad.toml"
    bad.write_text(text + '\n[search]\nkeyword_mode = "sometimes"\n')
    with pytest.raises(ConfigError, match="keyword_mode"):
        load_config(bad)
    with pytest.raises(ValueError):
        _Searcher(db.connect(":memory:"), keyword_mode="sometimes")


# ------------------------------------------------------------------ keyword mode

def _mode_library(con):
    """One clip whose words match the query and one whose vector does."""
    words = add_clip(con, add_video(con, "w.mp4"), 0, vec_text="mountain snow",
                     transcript="the zorblat word is spoken here")
    vector = add_clip(con, add_video(con, "v.mp4"), 0, vec_text="zorblat", transcript="nothing relevant")
    return words, vector


def test_default_mode_is_vector_only_unless_the_query_has_a_quoted_phrase(con):
    words, vector = _mode_library(con)
    s = _Searcher(con)                                   # the defaults
    assert s.keyword_mode == "quoted"
    res = s.search("zorblat", all_matches=True)
    assert res[0].clip_id == vector and all(r.ranks["keyword"] is None for r in res)
    assert s.timings["keyword"] < 0.01
    res = s.search('"zorblat"', all_matches=True)        # a quoted phrase brings the keyword retriever in
    by = {r.clip_id: r for r in res}
    assert by[words].ranks["keyword"] == 1 and by[vector].ranks["keyword"] is None
    assert by[words].snippet_is_match and "«zorblat»" in by[words].snippet.lower()


def test_quote_marks_without_a_phrase_do_not_count(con):
    _mode_library(con)
    s = _Searcher(con)
    for q in ('zorblat "', 'zorblat ""', 'zorblat " "', 'zorblat "()"'):
        assert all(r.ranks["keyword"] is None for r in s.search(q, all_matches=True)), q
    assert search.has_quoted_phrase('say "hi" now') and not search.has_quoted_phrase("say hi now")


def test_mode_always_and_never(con):
    words, vector = _mode_library(con)
    always = _Searcher(con, keyword_mode="always").search("zorblat", all_matches=True)
    assert {r.clip_id: r.ranks["keyword"] for r in always}[words] == 1
    never = _Searcher(con, keyword_mode="never")
    assert all(r.ranks["keyword"] is None for r in never.search('"zorblat"', all_matches=True))


def test_vector_only_results_still_show_a_snippet(con):
    cid = add_clip(con, add_video(con, "s.mp4"), 0, vec_text="a quiet harbour at dawn",
                   transcript="word " * 100, caption="boats in a harbour")
    cap = add_clip(con, add_video(con, "c.mp4"), 0, vec_text="a cat on a sofa", caption="a cat sleeping on a sofa")
    res = {r.clip_id: r for r in _Searcher(con).search("a quiet harbour at dawn", all_matches=True)}
    r = res[cid]
    assert r.ranks["keyword"] is None and not r.snippet_is_match
    assert r.snippet.startswith("word word") and 190 <= len(r.snippet) <= 202 and r.snippet.endswith("…")
    assert res[cap].snippet == "a cat sleeping on a sofa"          # no transcript or OCR: the caption


# ------------------------------------------------------------------ filters, duplicates, status

def test_language_filter_applies_before_truncation(con):
    en = add_clip(con, add_video(con, "en.mp4", speech="en"), 0, transcript="cat video")
    ja = add_clip(con, add_video(con, "ja.mp4", speech="ja"), 0, transcript="cat video two")
    txt = add_clip(con, add_video(con, "xx.mp4", speech="unknown", text="ja"), 0, transcript="cat video three")
    s = Searcher(con)
    assert set(ids(s.search("cat"))) == {en, ja, txt}
    assert set(ids(s.search("cat", lang="ja"))) == {ja, txt}      # speech or text language
    assert ids(s.search("cat", lang="EN")) == [en]
    assert s.search("cat", lang="fr") == []
    assert ids(s.search("cat", limit=1, lang="ja")) and len(s.search("cat", limit=1, lang="ja")) == 1


def test_only_done_originals_are_searchable(con):
    ok = add_video(con, "ok.mp4")
    cid = add_clip(con, ok, 0, transcript="needle here")
    for i, status in enumerate(["failed", "processing", "pending"]):
        add_clip(con, add_video(con, f"{status}.mp4", status=status), 0, transcript="needle here too")
    dup = add_video(con, "copy.mp4", status="duplicate", duplicate_of=ok, path="/lib/copy.mp4")
    add_clip(con, dup, 0, transcript="needle here copy")  # not expected, but must not show up
    res = Searcher(con).search("needle")
    assert ids(res) == [cid]


def test_duplicates_show_original_flagged(con):
    orig = add_video(con, "orig.mp4")
    cid = add_clip(con, orig, 0, transcript="needle")
    add_video(con, "copy1.mp4", status="duplicate", duplicate_of=orig, path="/lib/copy1.mp4")
    add_video(con, "copy2.mp4", status="duplicate", duplicate_of=orig, path="/lib/copy2.mp4")
    res = Searcher(con).search("needle")
    assert ids(res) == [cid]
    assert res[0].has_duplicates
    assert [d["path"] for d in res[0].duplicates] == ["/lib/copy1.mp4", "/lib/copy2.mp4"]


# ------------------------------------------------------------------ refresh, model lifecycle

def test_refresh_loads_new_vectors(con):
    v = add_video(con, "a.mp4")
    add_clip(con, v, 0, vec_text="first thing", transcript="first")
    s = Searcher(con)
    assert s.clip_count == 1
    new = add_clip(con, v, 1, vec_text="quantum llama", transcript="second")
    assert s.clip_count == 1
    assert new not in ids(s.search("quantum llama", all_matches=True))
    assert s.refresh() == 2
    top = s.search("quantum llama")[0]
    assert top.clip_id == new and top.ranks["vector"] == 1


def test_matrix_is_float16(con):
    add_clip(con, add_video(con, "a.mp4"), 0, transcript="x")
    s = Searcher(con)
    assert s._matrix.dtype.name == "float16" and s._matrix.shape == (1, embed.DIMS)


def test_embedder_is_lazy_device_choosable_and_unloadable(con, monkeypatch):
    add_clip(con, add_video(con, "a.mp4"), 0, transcript="hello")
    loads = []
    fake = FakeEmbedder()
    monkeypatch.setattr(embed, "load_model", lambda device="cuda": loads.append(device) or fake)

    s = Searcher(con, device="cpu")
    assert not s.loaded and s.last_used is None and loads == []
    s.search("hello")
    assert s.loaded and loads == ["cpu"] and s.last_used is not None
    s.search("hello again")
    assert loads == ["cpu"]                      # stays loaded
    s.set_device("cpu")
    assert s.loaded
    s.set_device("cuda")                         # device change unloads
    assert not s.loaded and s.device == "cuda"
    s.search("hello")
    assert loads == ["cpu", "cuda"]
    s.unload()
    assert not s.loaded
    s.unload()                                   # harmless twice


def test_idle_unload(con, monkeypatch):
    add_clip(con, add_video(con, "a.mp4"), 0, transcript="hello")
    s = Searcher(con)
    s.search("hello")
    assert not s.unload_if_idle(15) and s.loaded
    assert not s.unload_if_idle(0)               # 0 = never
    s.last_used -= 16 * 60
    assert not s.unload_if_idle(0) and s.loaded
    assert s.unload_if_idle(15) and not s.loaded


def test_idle_unload_parks_the_model_in_system_memory(con, monkeypatch):
    add_clip(con, add_video(con, "a.mp4"), 0, transcript="hello")
    loads, moves = [], []

    class Movable(FakeEmbedder):
        def move(self, device):
            moves.append(device)

    monkeypatch.setattr(embed, "load_model", lambda device="cuda": loads.append(device) or Movable())
    s = Searcher(con, device="cuda")
    s.search("hello")
    s.last_used -= 16 * 60
    assert s.unload_if_idle(15) and not s.loaded and moves == ["cpu"]
    s.search("hello again")                      # back from system memory, no load from disk
    assert s.loaded and loads == ["cuda"] and moves == ["cpu", "cuda"]

    s.last_used -= 16 * 60
    s.unload_if_idle(15)
    s.set_device("cpu")                          # a job takes the GPU: the parked copy is dropped
    s.set_device("cuda")
    s.search("hello")
    assert loads == ["cuda", "cuda"]

    s.unload()                                   # a plain unload never parks
    s.search("hello")
    assert loads == ["cuda", "cuda", "cuda"] and moves == ["cpu", "cuda", "cpu"]


def test_keyword_search_does_not_load_model_without_vectors(con):
    add_clip(con, add_video(con, "a.mp4"), 0, transcript="hello")
    con.execute("DELETE FROM clip_vec")
    s = Searcher(con)
    assert s.clip_count == 0
    assert len(s.search("hello")) == 1 and not s.loaded


def test_searcher_from_path_opens_connection_per_call(tmp_path):
    path = tmp_path / "x.db"
    con = db.connect(path)
    add_clip(con, add_video(con, "a.mp4"), 0, transcript="hello there")
    s = Searcher(path)
    assert s.clip_count == 1 and len(s.search("hello")) == 1
    add_clip(con, add_video(con, "b.mp4"), 0, transcript="hello again")
    assert len(s.search("hello")) == 2
    con.close()


def test_reranker_hook(con):
    a = add_clip(con, add_video(con, "a.mp4"), 0, transcript="needle one")
    b = add_clip(con, add_video(con, "b.mp4"), 0, transcript="needle")
    s = Searcher(con)
    first = ids(s.search("needle"))
    s.reranker = lambda q, rows: sorted(rows, key=lambda r: r.clip_id != (a if first[0] == b else b))
    assert ids(s.search("needle"))[0] != first[0]


# ------------------------------------------------------------------ CLI

@pytest.fixture
def library(config_file):
    cfg = load_config(config_file)
    ensure_folders(cfg)
    con = db.connect(cfg.folders.db_path)
    v = add_video(con, "talk.mp4", speech="en", text="ja", path="/lib/talk.mp4")
    add_clip(con, v, 0, transcript="the secret word is ZORBLAT", caption="a man at a podium",
             start=65, end=125)
    add_clip(con, v, 1, transcript="unrelated chatter here", start=125, end=150)
    add_clip(con, add_video(con, "other.mp4", speech="fr"), 0, transcript="bonjour tout le monde")
    con.close()
    return config_file


def test_cli_text_output(library, capsys):
    assert main(["-c", str(library), "search", '"zorblat"']) == 0     # a quoted phrase: keyword hit
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith(" 1  match ") and "talk.mp4  1:05–2:05  [en/ja]" in out[0]
    assert "more" not in out[0]          # the unrelated second clip is cut off
    assert "«ZORBLAT»" in out[1]
    assert len(out) == 2
    assert main(["-c", str(library), "search", '"zorblat"', "--all"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert "talk.mp4  1:05–2:05  [en/ja] +1 more" in out[0]
    assert any("other.mp4" in line for line in out)


def test_cli_options(library, capsys):
    assert main(["-c", str(library), "search", "zorblat", "-n", "1", "--lang", "fr"]) == 0
    assert "no good matches" in capsys.readouterr().out      # weak vector hit only
    assert main(["-c", str(library), "search", "zorblat", "-n", "1", "--lang", "fr", "--all"]) == 0
    assert "other.mp4" in capsys.readouterr().out
    assert main(["-c", str(library), "search", "zorblat", "--lang", "de", "--all"]) == 0
    assert capsys.readouterr().out.strip() == "no matches"


def test_cli_json(library, capsys):
    assert main(["-c", str(library), "search", '"zorblat"', "-n", "5", "--json", "--all"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["all"] is True
    assert data["query"] == '"zorblat"' and "total" in data["timings_ms"]
    first = data["results"][0]
    assert first["file_name"] == "talk.mp4" and first["start"] == 65 and first["more_total"] == 1
    assert first["ranks"]["keyword"] == 1 and "«ZORBLAT»" in first["snippet"]
    assert first["similarity"] is not None


def test_cli_cpu_flag_and_hostile_query(library, capsys, monkeypatch):
    devices = []
    fake = FakeEmbedder()
    monkeypatch.setattr(embed, "load_model", lambda device="cuda": devices.append(device) or fake)
    assert main(["-c", str(library), "search", '" AND (', "--cpu"]) == 0
    assert devices == ["cpu"]
    assert main(["-c", str(library), "search", "zorblat"]) == 0
    assert devices == ["cpu", "cuda"]
