"""Search evaluation: run a file of queries with known answers against the index.

Query file, one query per line:

    query text | expected ; alternative
    spoken: query text | expected

`#` starts a comment line, blank lines are ignored. The optional prefix names the query type
(`descriptive` when absent: see `QUERY_TYPES`). An expected video is a distinctive part of its
file name. Matching is forgiving: case, Unicode form (NFKC) and punctuation (quotes,
apostrophes, dashes, brackets) are ignored, and the pattern is matched against the name the
file had when it arrived and against its current name. A pattern that matches no video, or
several different ones, is a file error: the query is skipped and the error is reported.

Metrics are on the video level, in the order the results page shows. The rank of the first
correct video is taken with the relevance cutoff off, so recall is not hidden by it; whether
the correct video survives the cutoff, and how many wrong videos the cutoff leaves on the
page, are measured separately.

A `Variant` describes one way of searching (retrievers, weights, and optionally its own
vector matrix and a rerank function), so embedding-level experiments plug in later without
touching the harness.
"""

from __future__ import annotations

import re
import sqlite3
import unicodedata
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

from .experiment import matrix_loader
from .search import Row, Searcher

DEFAULT_TYPE = "descriptive"
QUERY_TYPES = ("descriptive", "spoken", "text", "exact", "nonenglish")
ALL_RESULTS = 1000     # enough to see every candidate clip's video
SHOWN = 20             # results on the page (the cutoff-on measurements look at this many)
CUTOFFS = (1, 5, 10)

_TYPE_PREFIX = re.compile(r"^\s*(" + "|".join(QUERY_TYPES) + r")\s*:\s*", re.IGNORECASE)


# --------------------------------------------------------------------------- query file

@dataclass
class EvalQuery:
    line: int
    text: str
    type: str
    patterns: list[str]
    expected: set[int] = field(default_factory=set)         # video ids (originals, not copies)
    expected_names: list[str] = field(default_factory=list)


@dataclass
class FileError:
    line: int
    message: str

    def __str__(self) -> str:
        return f"line {self.line}: {self.message}"


def normalize(text: str) -> str:
    """Case-, form- and punctuation-insensitive form used for matching names."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(ch for ch in text if not unicodedata.category(ch).startswith(("P", "S", "C")))
    return " ".join(text.split())


def parse_queries(text: str) -> tuple[list[EvalQuery], list[FileError]]:
    """Queries (patterns not resolved yet) and the lines that could not be read."""
    queries: list[EvalQuery] = []
    errors: list[FileError] = []
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "|" not in line:
            errors.append(FileError(n, "no '|' between the query and the expected video"))
            continue
        left, right = line.rsplit("|", 1)
        qtype = DEFAULT_TYPE
        m = _TYPE_PREFIX.match(left)
        if m:
            qtype = m.group(1).lower()
            left = left[m.end():]
        left = left.strip()
        patterns = [p.strip() for p in right.split(";") if p.strip()]
        if not left:
            errors.append(FileError(n, "empty query"))
        elif not patterns:
            errors.append(FileError(n, "no expected video"))
        else:
            queries.append(EvalQuery(n, left, qtype, patterns))
    return queries, errors


def load_videos(con: sqlite3.Connection) -> list[tuple[int, list[str], str]]:
    """(canonical video id, normalised names, display name) of every searchable video,
    one entry per record: copies are folded into the original they point at."""
    rows = con.execute(
        "SELECT v.id, v.orig_name, v.path, COALESCE(v.duplicate_of, v.id) AS canon, o.status "
        "FROM videos v JOIN videos o ON o.id = COALESCE(v.duplicate_of, v.id)").fetchall()
    return [(r["canon"], [normalize(r["orig_name"]), normalize(Path(r["path"]).name)], r["orig_name"])
            for r in rows if r["status"] == "done"]


def resolve(queries: list[EvalQuery], videos: list[tuple[int, list[str], str]]
            ) -> tuple[list[EvalQuery], list[FileError]]:
    """Fill in `expected` for each query; queries with a bad pattern are dropped and reported."""
    good: list[EvalQuery] = []
    errors: list[FileError] = []
    names = {vid: name for vid, _, name in videos}
    for q in queries:
        found: set[int] = set()
        problem = None
        for pat in q.patterns:
            key = normalize(pat)
            if not key:
                problem = f"expected {pat!r} has nothing left to match after ignoring punctuation"
                break
            hits = {vid for vid, hay, _ in videos if any(key in h for h in hay)}
            if not hits:
                problem = f"expected {pat!r} matches no video"
                break
            if len(hits) > 1:
                problem = (f"expected {pat!r} matches {len(hits)} different videos: "
                           + ", ".join(sorted(names[v] for v in hits)))
                break
            found |= hits
        if problem:
            errors.append(FileError(q.line, problem + "; query skipped"))
            continue
        q.expected = found
        q.expected_names = sorted(names[v] for v in found)
        good.append(q)
    return good, errors


def load_query_file(path: str | Path, con: sqlite3.Connection
                    ) -> tuple[list[EvalQuery], list[FileError]]:
    queries, errors = parse_queries(Path(path).read_text(encoding="utf-8"))
    good, more = resolve(queries, load_videos(con))
    return good, sorted(errors + more, key=lambda e: e.line)


# --------------------------------------------------------------------------- variants

@dataclass
class Variant:
    """One way of searching. Everything except the name is optional.

    `keyword_mode` overrides the searcher's mode for this variant (None: as configured).
    `matrix(searcher)` may return a replacement clip-vector matrix (rows in the order of
    `searcher._ids`, float16 or float32, same width as the query vectors); `rerank` is the
    searcher's reranker hook, `(query, rows) -> rows`. Embedding-level variants (caption in
    the embedding text, a visual-only vector, the reranker) are added by filling these in."""
    name: str
    retrievers: frozenset[str] = frozenset({"vector", "keyword"})
    weights: dict[str, float] | None = None
    keyword_mode: str | None = None
    matrix: Callable[[Searcher], np.ndarray | None] | None = None
    rerank: Callable[[str, list[Row]], list[Row]] | None = None
    description: str = ""


_BOTH = frozenset({"vector", "keyword"})
_VECTOR = frozenset({"vector"})

# `default`, `vector`, `hybrid`, `keyword` and `hybrid_equal` search the live index, so they follow the
# pipeline: since the visual caption, audio notes, speech and on-screen text became the embedding text,
# `vector` is what `composed_nosum` was. (Results from before that change used the speech + on-screen
# text vectors and are not comparable.) The keyword retriever is forced on (`always`) in the variants that
# name it, so they keep their meaning whatever `[search] keyword_mode` says.
VARIANTS: dict[str, Variant] = {v.name: v for v in (
    Variant("default", description="the search defaults: keyword retriever only for quoted phrases"),
    Variant("vector", retrievers=_VECTOR, description="vector retriever only"),
    Variant("hybrid", keyword_mode="always", description="vector + keyword retriever on every query"),
    Variant("keyword", retrievers=frozenset({"keyword"}), keyword_mode="always",
            description="keyword retriever only"),
    Variant("hybrid_equal", weights={"keyword": 1.0}, keyword_mode="always",
            description="hybrid with keyword weight 1.0"),
    # Experimental vectors (`videosearch experiment embed`): same frames, different text part.
    # The keyword index is the normal one, so only the vector side changes. `composed_nosum` is
    # the text the default pipeline embeds now.
    Variant("audio", retrievers=_VECTOR, matrix=matrix_loader("audio"),
            description="vector only; text part adds audio notes and the speech language"),
    Variant("rich", retrievers=_VECTOR, matrix=matrix_loader("rich"),
            description="vector only; text part is caption2, audio notes, speech, on-screen text"),
    Variant("audio_hybrid", keyword_mode="always", matrix=matrix_loader("audio"),
            description="audio vectors + keyword"),
    Variant("rich_hybrid", keyword_mode="always", matrix=matrix_loader("rich"),
            description="rich vectors + keyword"),
    Variant("composed", retrievers=_VECTOR, matrix=matrix_loader("composed"),
            description="vector only; visual caption, speech summary, audio notes, speech, on-screen text"),
    Variant("composed_novis", retrievers=_VECTOR, matrix=matrix_loader("composed_novis"),
            description="vector only; like composed without the visual caption"),
    Variant("composed_hybrid", keyword_mode="always", matrix=matrix_loader("composed"),
            description="composed vectors + keyword"),
    Variant("composed_nosum", retrievers=_VECTOR, matrix=matrix_loader("composed_nosum"),
            description="vector only; experiment copy of the default text (no speech summary)"),
    Variant("composed_nosum_hybrid", keyword_mode="always", matrix=matrix_loader("composed_nosum"),
            description="composed_nosum vectors + keyword"),
    Variant("composed_tr", retrievers=_VECTOR, matrix=matrix_loader("composed_tr"),
            description="vector only; like composed, the speech summary is an English rendering "
                        "of non-English speech only"),
    Variant("composed_tr_hybrid", keyword_mode="always", matrix=matrix_loader("composed_tr"),
            description="composed_tr vectors + keyword"),
    Variant("composed_wtr", retrievers=_VECTOR, matrix=matrix_loader("composed_wtr"),
            description="vector only; default text plus Whisper large-v3 English translation of "
                        "non-English speech"),
    Variant("composed_wtr_hybrid", keyword_mode="always", matrix=matrix_loader("composed_wtr"),
            description="composed_wtr vectors + keyword"),
    Variant("composed_wtr_turbo", retrievers=_VECTOR, matrix=matrix_loader("composed_wtr_turbo"),
            description="vector only; like composed_wtr with the large-v3-turbo translation"),
    Variant("composed_wtr_turbo_hybrid", keyword_mode="always",
            matrix=matrix_loader("composed_wtr_turbo"),
            description="composed_wtr_turbo vectors + keyword"),
)}

DEFAULT_VARIANTS = ("default", "vector", "hybrid", "keyword", "hybrid_equal")   # the experiments are asked for


@contextmanager
def applied(searcher: Searcher, variant: Variant) -> Iterator[None]:
    """Searcher set up for `variant`, restored afterwards."""
    saved = (searcher.weights, searcher.retrievers, searcher.matrix_override, searcher.reranker,
             searcher.keyword_mode)
    searcher.weights = {**saved[0], **(variant.weights or {})}
    searcher.retrievers = variant.retrievers
    searcher.keyword_mode = variant.keyword_mode or saved[4]
    searcher.matrix_override = variant.matrix(searcher) if variant.matrix else None
    searcher.reranker = variant.rerank
    try:
        yield
    finally:
        (searcher.weights, searcher.retrievers, searcher.matrix_override, searcher.reranker,
         searcher.keyword_mode) = saved


# --------------------------------------------------------------------------- measuring

@dataclass
class QueryResult:
    line: int
    query: str
    type: str
    expected: list[str]
    rank: int | None              # first correct video, cutoff off (None: not found)
    similarity: float | None      # cosine of the best clip of that video
    survives: bool                # correct video present with the cutoff on
    shown: int                    # videos on the page with the cutoff on
    correct_shown: int
    wrong_shown: int
    top1: str | None              # top video, cutoff off


def measure(searcher: Searcher, q: EvalQuery) -> QueryResult:
    full = searcher.search(q.text, limit=ALL_RESULTS, all_matches=True)
    rank = next((i for i, r in enumerate(full, 1) if r.video_id in q.expected), None)
    sim = full[rank - 1].similarity if rank else None
    kept = searcher.search(q.text, limit=ALL_RESULTS)
    shown = kept[:SHOWN]
    correct = sum(r.video_id in q.expected for r in shown)
    return QueryResult(
        q.line, q.text, q.type, q.expected_names, rank, sim,
        any(r.video_id in q.expected for r in kept), len(shown), correct, len(shown) - correct,
        full[0].file_name if full else None)


def summarize(results: list[QueryResult]) -> dict:
    n = len(results)
    if not n:
        return {"n": 0}
    out: dict = {"n": n}
    for k in CUTOFFS:
        out[f"recall@{k}"] = sum(r.rank is not None and r.rank <= k for r in results) / n
    out["mrr"] = sum(1 / r.rank for r in results if r.rank) / n
    out["found"] = sum(r.rank is not None for r in results) / n
    out["survives"] = sum(r.survives for r in results) / n
    shown = sum(r.shown for r in results)
    out["precision_shown"] = sum(r.correct_shown for r in results) / shown if shown else None
    out["mean_wrong_shown"] = sum(r.wrong_shown for r in results) / n
    out["mean_shown"] = shown / n
    return out


def summarize_all(results: list[QueryResult]) -> dict[str, dict]:
    groups = {"all": results}
    for t in dict.fromkeys(r.type for r in results):
        groups[t] = [r for r in results if r.type == t]
    return {name: summarize(rs) for name, rs in groups.items()}


def run(searcher: Searcher, queries: list[EvalQuery], variants: list[Variant]) -> dict:
    """Run every query under every variant; query vectors are computed once and reused."""
    searcher.query_cache = {}
    try:
        report = {}
        for v in variants:
            with applied(searcher, v):
                results = [measure(searcher, q) for q in queries]
            report[v.name] = {"description": v.description, "summary": summarize_all(results),
                              "queries": [asdict(r) for r in results]}
    finally:
        searcher.query_cache = None
    return report


# --------------------------------------------------------------------------- output

def _pct(x: float | None) -> str:
    return "  - " if x is None else f"{100 * x:3.0f}%"


def _cut(text: str | None, width: int) -> str:
    text = " ".join((text or "-").split())
    return text if len(text) <= width else text[:width - 1] + "…"


def format_summary(report: dict) -> str:
    head = (f"{'variant':<13}{'type':<12}{'n':>3}  {'R@1':>4} {'R@5':>4} {'R@10':>4}  {'MRR':>5}  "
            f"{'found':>5} {'kept':>5}  {'prec':>5} {'wrong':>5}")
    lines = [head, "-" * len(head)]
    for name, data in report.items():
        for group, s in data["summary"].items():
            if not s["n"]:
                continue
            lines.append(
                f"{name if group == 'all' else '':<13}{group:<12}{s['n']:>3}  "
                f"{_pct(s['recall@1'])} {_pct(s['recall@5'])} {_pct(s['recall@10']):>4}  "
                f"{s['mrr']:>5.3f}  {_pct(s['found']):>5} {_pct(s['survives']):>5}  "
                f"{_pct(s['precision_shown']):>5} {s['mean_wrong_shown']:>5.1f}")
    lines += ["", "found = correct video anywhere (cutoff off); kept = correct video survives the "
              "cutoff; prec = share of shown results that are correct (cutoff on); wrong = mean "
              "wrong videos shown per query"]
    return "\n".join(lines)


def format_queries(rows: list[dict]) -> str:
    head = f"{'line':>4}  {'type':<11} {'query':<44} {'expected':<26} {'rank':>4} {'sim':>5} {'kept':<4}  top-1"
    lines = [head, "-" * len(head)]
    for r in rows:
        sim = "  -  " if r["similarity"] is None else f"{r['similarity']:.2f}"
        rank = "miss" if r["rank"] is None else str(r["rank"])
        lines.append(f"{r['line']:>4}  {r['type']:<11} {_cut(r['query'], 44):<44} "
                     f"{_cut(' ; '.join(r['expected']), 26):<26} {rank:>4} {sim:>5} "
                     f"{'yes' if r['survives'] else 'no':<4}  {_cut(r['top1'], 30)}")
    return "\n".join(lines)
