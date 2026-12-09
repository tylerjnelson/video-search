"""Hybrid search: vector kNN + FTS5 keyword search, merged with RRF, grouped by video.

`Searcher` is meant to live as long as the service: it keeps every clip vector in RAM
(float16) and loads the query embedder on first use, on the device the caller chooses.
`unload()` frees the model (the matrix stays); `last_used` lets the service unload it
after idle time.

Retrievers (top `CANDIDATES` each, filters applied before truncation). The keyword retriever
takes part according to `keyword_mode`: "quoted" (default: only when the query contains a
"quoted phrase", otherwise the search is meaning-only), "always" or "never".
  * vector:  query embedded with the query instruction, cosine via matrix product.
  * subject: always on (not tied to `keyword_mode`): the query's content words and two-word
             phrases are canonicalised (`subjects.canonical`) and clips whose `subjects`
             contain one of them are ranked by the number of matched terms, then by the
             position of the matched subject (first subject = strongest).
  * action:  always on: the "who does what" phrases of a clip (`clips.actions`, see `actions.py`).
             A phrase matches when its verb has the same stem as a query word (sing, sings,
             singing, sang; run, running, ran), strongly when its subject is also a query noun
             (canonical, like the subject retriever). Strong clips rank first, then by the
             number of matched phrases, then by the position of the first one. Only strong
             hits are exempt from the relevance cutoff.
  * names:   always on: the named things of a clip (`clips.names`, `clips.characters`, see
             `names.py`). An entry matches fully when all its words occur as whole words in the
             query, in any order, and partially when a multi-word entry shares one specific word
             of 3+ letters with it. Full matches rank first, then more matched entries, then more
             matched query words. Only full matches are exempt from the relevance cutoff.
  * tag:     always on: the manual tags of a video (`tags.py`). A tag matches when its words occur
             as a whole-word sequence in the query (a one-word tag equals a query word), or,
             weaker, when a query word equals one word of a multi-word tag and that word is rare
             in the library (`_common_words`; "man" never is). Videos rank by full
             matches first, then by the number of query words matched. Every clip of a matching
             video gets the video's rank (the other retrievers pick its best clip).
  * notes:   always on: the free-text notes of a video (`notes.py`). A note matches by meaning
             (the best cosine of the query vector with the vectors of the note's pieces is at
             least `notes.MIN_SIM`; missing piece vectors are embedded and saved here) and by
             words: fully when every non-stop word of the query is a whole word of the note,
             partially when at least half are. Full word hits and meaning hits rank first, by
             (full word, cosine), then partial ones; one rank per video, given to all its clips.
             Meaning hits and full word hits are exempt from the relevance cutoff.
  * keyword: FTS5 BM25 over `clips_fts` (unicode61) and, for tokens of 3+ characters,
             `clips_fts_tri` (trigram, which is what finds CJK substrings). A clip's
             keyword rank is the better of its two ranks, so a word-and-substring hit is
             not counted twice against the vector retriever.

The MATCH expression is built from quoted tokens only, so user text can never be FTS5
syntax. Tokens are OR-ed: BM25 ranks clips matching more (and rarer) terms first, while
a clip matching one term of a long query still shows up. A "quoted phrase" stays a phrase.

Meaning first, words as a boost. A keyword hit only takes part in the fusion when it is
strong (`COVERAGE_*`): the clip matches a quoted phrase of the query, or matches enough of
its content terms (all of them for 1-2 terms, at least half for 3 or more). Coverage is
counted per clip and per term over both indexes (one FTS5 MATCH per term, restricted to the
candidate clips). A clip matching one word of a long query gets no keyword credit.

A subject hit is exact (the stored subject, or the last word of a longer one such as "black
cat", equals the canonical term) and needs no coverage gate. It is fused with weight
`DEFAULT_WEIGHTS["subject"]` and is not exempt from the relevance cutoff (a common subject would
otherwise let every clip of it through).

  * confirmed: always on: queries the user confirmed with "this is the video I wanted"
             (`confirmed.py`). A stored query matches when its normal form equals the search's
             (exact) or the cosine of the two query vectors is at least `confirmed.MIN_SIM`;
             exact matches rank first, then by cosine, one rank per video. Only the confirmed
             clip gets the rank (so the card shows it); if that clip is gone, every clip of the
             video does. Stored vectors missing from the table are embedded and saved here.

An action hit is fused with weight `DEFAULT_WEIGHTS["action"]` (like a subject hit), a names hit
with `DEFAULT_WEIGHTS["names"]`, or with `DEFAULT_WEIGHTS["name_query"]` (as strong as a tag) when
the query is only a name (`Searcher._name_query_clips`).

A tag hit needs no coverage gate either and is fused with weight `DEFAULT_WEIGHTS["tag"]`, high
enough that a tagged video beats a plain vector hit.

A notes hit is fused with weight `DEFAULT_WEIGHTS["notes"]`, like a tag hit.

A confirmed hit is fused with weight `DEFAULT_WEIGHTS["confirmed"]`, high enough that a confirmed
video comes first for the same or a similar query.

Relevance cutoff: a clip without a (gated) keyword hit, a strong action hit, a full names hit, a tag hit, a strong notes hit or a confirmed hit is dropped when its raw cosine is
below `MIN_SIMILARITY` or more than `SIMILARITY_MARGIN` below the best cosine of the query.
Both values are provisional (see spec/deferred.md). `all_matches=True` switches the cutoff off.

Videos that are not `done`, and duplicate records (they point at an original that is
shown instead, flagged as having duplicates), never appear.
"""

from __future__ import annotations

import logging
import math
import re
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import (actions as actmod, audio, confirmed as confmod, db, embed, names as namesmod, neardup, notes as notemod,
               subjects as subj, tags as tagmod)
from .config import KEYWORD_MODES

log = logging.getLogger(__name__)

CANDIDATES = 100          # per retriever
RRF_K = 60
MORE_MATCHES = 10         # other clips of a video listed under its best clip
SNIPPET_CHARS = 200
SNIPPET_TOKENS = 24
HL_OPEN, HL_CLOSE = "«", "»"   # around query terms in snippets; escape the text before using as HTML
CHUNK = 8192              # rows converted to float32 at a time (numpy float16 matmul is slow)
# Meaning first, words as a boost. Subjects, actions and names are tie-breakers: at equal weight
# with the vector they promoted every clip sharing a common word ("cat", "man holding") above the
# best visual match (measured on a labelled query set of a real library).
DEFAULT_WEIGHTS = {"vector": 1.0, "keyword": 0.5, "subject": 0.2, "action": 0.1,
                   "names": 0.4, "name_query": 1.5, "tag": 1.5, "notes": 1.5, "confirmed": 2.0}
MIN_SIMILARITY = 0.30     # provisional (spec/deferred.md): absolute cosine floor
SIMILARITY_MARGIN = 0.12  # provisional (spec/deferred.md): max distance below the best cosine
SHORT_QUERY_TERMS = 2     # up to this many terms, a keyword hit must cover all of them
COVERAGE_FRACTION = 0.5   # longer queries: share of terms a keyword hit must cover
SUBJECT_CANDIDATES = 2000 # subject hits kept (every clip with the subject should be found)
ACTION_CANDIDATES = 2000  # action hits kept
NAMES_CANDIDATES = 2000   # names hits kept
TAG_CANDIDATES = 2000     # clips of tag-matching videos kept
RARE_MAX_SHARE = 0.03   # a word in at most this share of clips is rare (partial tag matches)
RARE_MIN_CLIPS = 2      # ... or in at most this many clips, for small libraries
RECENT_QUERIES = 32       # query vectors kept for confirming a result without a model call


# --------------------------------------------------------------------------- query text

_PHRASE = re.compile(r'"([^"]*)"')
# Function words that would otherwise match nearly every caption; only dropped from the
# keyword query when other terms remain (the vector retriever still sees the full query).
STOPWORDS = frozenset(
    "a an the of to in on at by for with from and or is are was were be it its this that "
    "as i you he she we they my your his her our their there here do does did".split())


# Words of a query about the clip rather than its subject.
QUERY_FILLER = frozenset("video videos clip clips footage scene showing shows someone something".split())


def query_parts(text: str) -> list[tuple[str, bool]]:
    """(term, is_quoted_phrase) pairs: see `query_terms`."""
    terms = [(p.strip(), True) for p in _PHRASE.findall(text)]
    rest = _PHRASE.sub(" ", text).replace('"', " ")
    terms += [(w, False) for w in rest.split()]
    terms = [t for t in terms if any(ch.isalnum() for ch in t[0])]
    content = [t for t in terms if t[0].lower() not in STOPWORDS]
    return content or terms


def has_quoted_phrase(text: str) -> bool:
    """True when the query holds a "quoted phrase" with at least one letter or digit in it."""
    return any(any(ch.isalnum() for ch in p) for p in _PHRASE.findall(text))


def query_terms(text: str) -> list[str]:
    """Phrases (from "quoted" parts) and whitespace-separated words that contain a letter or digit.

    Stop words are left out unless nothing else is left."""
    return [t for t, _ in query_parts(text)]


def subject_terms(text: str) -> list[str]:
    """Canonical subject terms of a query: each content word and each two-word phrase of
    neighbouring content words (so "video game" and "cat" are both tried), no repeats."""
    words = [re.sub(r"[^\w'-]+", " ", w).strip() for w in text.lower().split()]
    words = [w for w in words if w]
    skip = STOPWORDS | QUERY_FILLER
    singles = [w for w in words if w not in skip]
    pairs = [f"{a} {b}" for a, b in zip(words, words[1:]) if a not in skip and b not in skip]
    out: list[str] = []
    for term in [*singles, *pairs]:
        c = subj.canonical(term)
        if c and c not in out:
            out.append(c)
    return out


def action_query(text: str) -> tuple[set[str], set[str]]:
    """(verb stems, canonical nouns) of a query for the action retriever. Stems come from every
    content word; nouns are the canonical subject terms."""
    return actmod.query_stems(text, STOPWORDS | QUERY_FILLER), set(subject_terms(text))


def required_coverage(n_terms: int) -> int:
    """How many distinct query terms a keyword hit must match to count."""
    if n_terms <= SHORT_QUERY_TERMS:
        return n_terms
    return math.ceil(n_terms * COVERAGE_FRACTION)


def match_expression(terms: list[str], min_chars: int = 1) -> str | None:
    """OR of quoted terms (`"` doubled), or None if nothing is left."""
    quoted = ['"' + t.replace('"', '""') + '"' for t in terms if len(t) >= min_chars]
    return " OR ".join(quoted) or None


# --------------------------------------------------------------------------- results

@dataclass
class ClipHit:
    clip_id: int
    start: float
    end: float
    score: float
    ranks: dict[str, int | None]    # per retriever: vector, keyword, word, trigram, subject, action, names, tag, notes, confirmed (1-based)
    similarity: float | None = None  # raw cosine of the query and this clip


@dataclass
class VideoResult:
    video_id: int
    clip_id: int
    file_name: str
    path: str
    sha256: str
    start: float
    end: float
    caption: str | None
    snippet: str | None             # keyword hit: FTS5 snippet with «terms»; else the start of the text
    snippet_is_match: bool
    thumbnail: str | None
    speech_lang: str | None
    text_lang: str | None
    has_duplicates: bool
    duplicates: list[dict]          # [{video_id, path}] of exact copies recorded for this video
    score: float                    # RRF score of the best clip
    ranks: dict[str, int | None]    # per-retriever rank of the best clip
    similarity: float | None = None  # raw cosine of the query and the best clip (None: no vector)
    translation: str | None = None   # English text of the best clip's non-English speech
    subjects: list[str] = field(default_factory=list)   # main subjects of the best clip
    actions: list[str] = field(default_factory=list)    # action phrases of the best clip
    names: list[str] = field(default_factory=list)      # named things of the best clip (model's names, then tagger's characters)
    tags: list[str] = field(default_factory=list)       # the user's manual tags of the video
    notes: str = ""               # the user's free-text notes of the video
    sound_notes: str = ""         # audio-stage notes of the best clip ("music", "loud; laughter")
    confirmed: bool = False       # the video is confirmed for exactly this query (normal form)
    confirmed_queries: list[str] = field(default_factory=list)   # all queries confirmed for it
    possible_duplicates: list[dict] = field(default_factory=list)  # [{video_id, path, score, pair_id}]
    more_matches: list[ClipHit] = field(default_factory=list)
    more_total: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Row:
    """A merged candidate before grouping."""
    clip_id: int
    score: float
    ranks: dict[str, int | None]
    similarity: float | None = None


@dataclass
class _Vec:
    """Vector retriever output: ranked clip ids plus the raw cosines."""
    ranked: list[int]
    scores: np.ndarray              # cosine per matrix row (-inf: filtered out)
    pos: dict[int, int]             # clip id -> matrix row
    best: float | None              # best cosine of this query (after the language filter)

    def sim(self, clip_id: int) -> float | None:
        i = self.pos.get(clip_id)
        if i is None or not np.isfinite(self.scores[i]):
            return None
        return float(self.scores[i])


# --------------------------------------------------------------------------- searcher

class Searcher:
    """Hybrid searcher over one library database.

    `db_source` is a path (a connection is opened per operation, so one Searcher can be
    used from several threads) or an open connection (used as is, e.g. in tests).
    """

    def __init__(self, db_source: str | Path | sqlite3.Connection, sidecars: Path | None = None,
                 device: str = "cuda", weights: dict[str, float] | None = None,
                 reranker: Callable[[str, list[Row]], list[Row]] | None = None,
                 min_similarity: float = MIN_SIMILARITY, margin: float = SIMILARITY_MARGIN,
                 keyword_mode: str = "quoted"):
        if keyword_mode not in KEYWORD_MODES:
            raise ValueError(f"keyword_mode must be one of {', '.join(KEYWORD_MODES)}")
        self._source = db_source
        self.sidecars = Path(sidecars) if sidecars else None
        self.device = device
        self.weights = {**DEFAULT_WEIGHTS, **(weights or {})}
        self.min_similarity = min_similarity
        self.margin = margin
        self.keyword_mode = keyword_mode   # "quoted" | "always" | "never"
        self.hidden = 0               # clips the cutoff dropped in the last search
        self.reranker = reranker      # hook: (query, merged rows) -> reordered rows; off by default
        self.last_used: float | None = None   # time.time() of the last search
        self.timings: dict[str, float] = {}   # seconds spent in the last search, by step
        # Hooks for the evaluation harness (see eval.py); the service leaves them alone.
        self.retrievers = frozenset({"vector", "keyword", "subject", "action", "names", "tag", "notes", "confirmed"})   # which retrievers take part
        self.matrix_override: np.ndarray | None = None       # replaces the clip vectors (rows as `_ids`)
        self.query_cache: dict[str, np.ndarray] | None = None  # memoises query vectors when a dict
        self._embedder = None
        self._parked = None   # (embedder, device): an idle-unloaded model kept in system memory
        self._recent: dict[str, np.ndarray] = {}   # last query vectors, so confirming needs no model call
        self._model_lock = threading.Lock()
        self._data_lock = threading.Lock()   # keeps refresh() from swapping the arrays mid-search
        self._ids = np.zeros(0, dtype=np.int64)
        self._matrix = np.zeros((0, embed.DIMS), dtype=np.float16)
        self._langs: dict[int, tuple[str, str]] = {}   # clip id -> (speech, text), lower-case
        self._masks: dict[str, np.ndarray] = {}
        self._pos: dict[int, int] = {}
        self.refresh()

    @classmethod
    def from_config(cls, cfg, device: str = "cuda") -> "Searcher":
        """A searcher for `cfg.folders` with the `[search]` weights and cutoff."""
        return cls(cfg.folders.db_path, sidecars=cfg.folders.sidecars, device=device,
                   weights={"keyword": cfg.search.keyword_weight},
                   min_similarity=cfg.search.min_similarity, margin=cfg.search.similarity_margin,
                   keyword_mode=cfg.search.keyword_mode)

    # ---- connection

    def _connect(self) -> tuple[sqlite3.Connection, bool]:
        if isinstance(self._source, sqlite3.Connection):
            return self._source, False
        return db.connect(self._source), True

    # ---- vectors

    def refresh(self) -> int:
        """(Re)load all clip vectors of searchable videos. Returns the number of clips."""
        con, own = self._connect()
        try:
            ok = {r[0]: ((r[1] or "").lower(), (r[2] or "").lower()) for r in con.execute(
                "SELECT c.id, v.speech_lang, v.text_lang FROM clips c JOIN videos v ON v.id=c.video_id "
                "WHERE v.status='done' AND v.duplicate_of IS NULL AND v.missing=0")}
            ids: list[int] = []
            rows: list[np.ndarray] = []
            for cid, blob in con.execute("SELECT clip_id, embedding FROM clip_vec"):
                if cid in ok:
                    ids.append(cid)
                    rows.append(np.frombuffer(blob, dtype=np.float32).astype(np.float16))
        finally:
            if own:
                con.close()
        matrix = np.stack(rows) if rows else np.zeros((0, embed.DIMS), dtype=np.float16)
        ids_arr = np.asarray(ids, dtype=np.int64)
        pos = {c: i for i, c in enumerate(ids)}
        with self._data_lock:
            self._ids, self._matrix, self._langs, self._masks, self._pos = ids_arr, matrix, ok, {}, pos
        return len(ids)

    @property
    def clip_count(self) -> int:
        return len(self._ids)

    def _lang_mask(self, lang: str) -> np.ndarray:
        lang = lang.lower()
        mask = self._masks.get(lang)
        if mask is None:
            mask = np.fromiter((lang in self._langs[int(c)] for c in self._ids), dtype=bool,
                               count=len(self._ids))
            self._masks[lang] = mask
        return mask

    # ---- query embedder

    @property
    def loaded(self) -> bool:
        return self._embedder is not None

    def set_device(self, device: str) -> None:
        """Switch the query embedder to another device (unloads it if the device changes)."""
        if device != self.device:
            self.unload()
            self.device = device

    def _query_vector(self, query: str) -> np.ndarray:
        if self.query_cache is not None and query in self.query_cache:
            return self.query_cache[query]
        vec = self._embed_query(query)
        if self.query_cache is not None:
            self.query_cache[query] = vec
        return vec

    def query_vector(self, query: str) -> np.ndarray:
        """Unit vector of a query: the one of a recent search when there is one (no model call),
        else embedded now (which loads the model if needed)."""
        query = query.strip()
        vec = self._recent.get(query)
        return vec if vec is not None else self._query_vector(query)

    def _ensure_loaded(self) -> None:
        """Load the query embedder if needed (caller holds `_model_lock`)."""
        if self._embedder is not None:
            return
        t0 = time.perf_counter()
        parked, self._parked = self._parked, None
        if parked is not None and parked[1] == self.device:
            parked[0].move(self.device)        # back from system memory
            self._embedder = parked[0]
        else:
            self._embedder = embed.load_model(self.device)
        self.timings["load"] = time.perf_counter() - t0

    def warm(self, device: str) -> bool:
        """Load the query embedder ahead of the next search, if it is meant to run on `device`
        and there are vectors to search (a job may have moved it elsewhere since)."""
        with self._model_lock:
            if self.device != device or not len(self._ids) or "vector" not in self.retrievers:
                return False
            self._ensure_loaded()
            return True

    def _embed_query(self, query: str) -> np.ndarray:
        with self._model_lock:
            self._ensure_loaded()
            vec = embed.unit(self._embedder.embed_query(query))
            self._recent.pop(query, None)
            self._recent[query] = vec
            while len(self._recent) > RECENT_QUERIES:
                del self._recent[next(iter(self._recent))]
            return vec

    def unload(self, park: bool = False) -> None:
        """Free the query embedder (and its GPU memory); the vector matrix stays.

        `park=True` (the idle unload) keeps a GPU model's weights in system memory, so the
        next query moves them back in a second or two; a cold load reads the multi-gigabyte
        checkpoint from disk, which on a slow disk takes a minute or more. A plain unload
        (a job taking the GPU, a device switch) drops a parked copy too."""
        with self._model_lock:
            embedder, self._embedder = self._embedder, None
            if not park:
                self._parked = None
            elif embedder is not None and self.device != "cpu" and hasattr(embedder, "move"):
                try:
                    embedder.move("cpu")
                    self._parked = (embedder, self.device)
                except Exception:
                    log.exception("could not park the query model in system memory")
                    self._parked = None
            embedder = None
        import gc

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def unload_if_idle(self, minutes: float) -> bool:
        """Unload when the model has been unused for `minutes` (<= 0 means never)."""
        if minutes > 0 and self.loaded and self.last_used is not None \
                and time.time() - self.last_used >= minutes * 60:
            self.unload(park=True)
            return True
        return False

    # ---- retrievers

    def _vector_ranking(self, query: str, lang: str | None) -> _Vec:
        if not len(self._ids) or "vector" not in self.retrievers:
            return _Vec([], np.zeros(0, dtype=np.float32), {}, None)
        q = self._query_vector(query)
        with self._data_lock:
            ids, pos = self._ids, self._pos
            matrix = self._matrix if self.matrix_override is None else self.matrix_override
            if q.shape[0] != matrix.shape[1]:
                raise RuntimeError("query vector size does not match the index")
            scores = np.empty(len(ids), dtype=np.float32)
            for i in range(0, len(ids), CHUNK):
                scores[i:i + CHUNK] = matrix[i:i + CHUNK].astype(np.float32) @ q
            if lang:
                scores = np.where(self._lang_mask(lang), scores, -np.inf)
        n = min(CANDIDATES, len(scores))
        top = np.argpartition(-scores, n - 1)[:n]
        top = top[np.argsort(-scores[top], kind="stable")]
        ranked = [int(ids[i]) for i in top if np.isfinite(scores[i])]
        best = float(scores[top[0]]) if ranked else None
        return _Vec(ranked, scores, pos, best)

    @staticmethod
    def _fts_ranking(con: sqlite3.Connection, table: str, expr: str | None,
                     lang: str | None) -> list[int]:
        if not expr:
            return []
        sql = (f"SELECT {table}.rowid FROM {table} JOIN clips c ON c.id = {table}.rowid "
               f"JOIN videos v ON v.id = c.video_id WHERE {table} MATCH ? "
               "AND v.status='done' AND v.duplicate_of IS NULL AND v.missing=0")
        args: list = [expr]
        if lang:
            sql += " AND (lower(v.speech_lang) = ? OR lower(v.text_lang) = ?)"
            args += [lang.lower()] * 2
        sql += f" ORDER BY bm25({table}) LIMIT ?"
        args.append(CANDIDATES)
        try:
            return [r[0] for r in con.execute(sql, args)]
        except sqlite3.OperationalError as e:  # should not happen: expressions are quoted
            log.warning("keyword search failed for %r: %s", expr, e)
            return []

    @staticmethod
    def _subject_ranking(con: sqlite3.Connection, terms: list[str],
                         lang: str | None) -> list[int]:
        """Clips whose subjects contain one of the canonical `terms` (a subject equals the term,
        or a longer subject ends with it: "black cat" for "cat"). Clips matching more terms come
        first, then the earlier the matched subject stands in the clip's list."""
        if not terms:
            return []
        # Canonical terms hold no LIKE wildcards (see `subjects.canonical`).
        like = " OR ".join("c.subjects LIKE ?" for _ in terms)
        args: list = [f"%{t}%" for t in terms]
        sql = ("SELECT c.id, c.subjects FROM clips c JOIN videos v ON v.id = c.video_id "
               f"WHERE ({like}) AND v.status='done' AND v.duplicate_of IS NULL AND v.missing=0")
        if lang:
            sql += " AND (lower(v.speech_lang) = ? OR lower(v.text_lang) = ?)"
            args += [lang.lower()] * 2
        hits: list[tuple[int, int, int]] = []     # (-matched terms, best position, clip id)
        for cid, stored in con.execute(sql, args):
            subs = subj.split_subjects(stored)
            positions = []
            for t in terms:
                at = [i for i, s in enumerate(subs) if s == t or s.endswith(" " + t)]
                if at:
                    positions.append(at[0])
            if positions:
                hits.append((-len(positions), min(positions), cid))
        hits.sort()
        return [cid for _, _, cid in hits[:SUBJECT_CANDIDATES]]

    @staticmethod
    def _action_ranking(con: sqlite3.Connection, query: str,
                        lang: str | None) -> tuple[list[int], set[int]]:
        """(clip ids best first, the strong ones) for the clips whose action phrases match the
        query (see `actions.match_clip`): strong matches first, then more matched phrases, then
        the earlier phrase."""
        stems, nouns = action_query(query)
        if not stems:
            return [], set()
        # Pre-filter on the stems (and irregular spellings): a stem is a prefix of the plain
        # forms ("danc" in "dancing"). Stems hold only letters, digits, "'" and "-" (no wildcards).
        likes = sorted(stems | actmod.surface_forms(stems))
        where = " OR ".join("c.actions LIKE ?" for _ in likes)
        args: list = [f"%{t}%" for t in likes]
        sql = ("SELECT c.id, c.actions FROM clips c JOIN videos v ON v.id = c.video_id "
               f"WHERE ({where}) AND v.status='done' AND v.duplicate_of IS NULL AND v.missing=0")
        if lang:
            sql += " AND (lower(v.speech_lang) = ? OR lower(v.text_lang) = ?)"
            args += [lang.lower()] * 2
        hits: list[tuple[int, int, int, int]] = []     # (not strong, -matched, first position, clip id)
        strong_ids: set[int] = set()
        for cid, stored in con.execute(sql, args):
            count, first, strong = actmod.match_clip(actmod.split_actions(stored), stems, nouns)
            if count:
                hits.append((0 if strong else 1, -count, first, cid))
                if strong:
                    strong_ids.add(cid)
        hits.sort()
        kept = hits[:ACTION_CANDIDATES]
        return [h[3] for h in kept], strong_ids & {h[3] for h in kept}

    @staticmethod
    def _names_ranking(con: sqlite3.Connection, query: str,
                       lang: str | None) -> tuple[list[int], set[int]]:
        """(clip ids best first, the full matches) for the clips whose names or characters match
        the query (see `names.match_entries`): full matches first, then more matched entries, then
        more matched query words."""
        qwords = tagmod.words(query)
        probe = sorted({w for w in qwords if w not in STOPWORDS and w not in namesmod.GENERIC})
        if not probe:
            return [], set()
        # Pre-filter on the query words; `_` is a LIKE wildcard in a word, which only widens it.
        where = " OR ".join("c.names LIKE ? OR c.characters LIKE ?" for _ in probe)
        args: list = [f"%{w}%" for w in probe for _ in range(2)]
        sql = ("SELECT c.id, c.names, c.characters, c.caption, c.subjects FROM clips c JOIN videos v ON v.id = c.video_id "
               f"WHERE ({where}) AND v.status='done' AND v.duplicate_of IS NULL AND v.missing=0")
        if lang:
            sql += " AND (lower(v.speech_lang) = ? OR lower(v.text_lang) = ?)"
            args += [lang.lower()] * 2
        hits: list[tuple[tuple, int]] = []
        full_ids: set[int] = set()
        for cid, stored_names, stored_chars, caption, subjects in con.execute(sql, args):
            entries = namesmod.combined(stored_names, stored_chars,
                                        drawn=namesmod.looks_drawn(caption, subjects))
            m = namesmod.match_entries(entries, qwords, STOPWORDS)
            if m:
                hits.append((namesmod.rank_key(m), cid))
                if m.full:
                    full_ids.add(cid)
        hits.sort()
        kept = hits[:NAMES_CANDIDATES]
        return [cid for _, cid in kept], full_ids & {cid for _, cid in kept}

    @staticmethod
    def _name_query_clips(con: sqlite3.Connection, query: str, full_ids: set[int]) -> set[int]:
        """The clips among `full_ids` (full names matches) whose matched names cover every word of
        the query that is not a stop word or generic: the query is only a name ("frieren",
        "gus fring"). The vector retriever cannot know such a name, so these hits are fused with
        the weight of a tag (`name_query`) instead of the tie-breaker weight of `names`."""
        if not full_ids:
            return set()
        qwords = tagmod.words(query)
        need = {i for i, w in enumerate(qwords) if w not in STOPWORDS and w not in namesmod.GENERIC}
        if not need:
            return set()
        q = ",".join("?" * len(full_ids))
        out = set()
        for cid, stored_names, stored_chars, caption, subjects in con.execute(
                f"SELECT id, names, characters, caption, subjects FROM clips WHERE id IN ({q})",
                sorted(full_ids)):
            entries = namesmod.combined(stored_names, stored_chars,
                                        drawn=namesmod.looks_drawn(caption, subjects))
            m = namesmod.match_entries(entries, qwords, STOPWORDS)
            if m.full and need <= m.covered:
                out.add(cid)
        return out

    @staticmethod
    def _tag_ranking(con: sqlite3.Connection, query: str, lang: str | None) -> dict[int, int]:
        """Clip id -> rank for the clips of videos whose manual tags match the query (see
        `tags.match_tags`). All clips of one video share its rank; videos with a full tag match
        come first, then those matching more query words."""
        qwords = tagmod.words(query)
        if not qwords:
            return {}
        sql = ("SELECT v.id, v.tags FROM videos v WHERE v.tags IS NOT NULL AND v.tags != '' "
               "AND v.status='done' AND v.duplicate_of IS NULL AND v.missing=0")
        args: list = []
        if lang:
            sql += " AND (lower(v.speech_lang) = ? OR lower(v.text_lang) = ?)"
            args += [lang.lower()] * 2
        hits: list[tuple[int, int, int]] = []     # (not full, -query words matched, video id)
        rows = con.execute(sql, args).fetchall()
        # A partial match counts only on a word that is rare in the library: with "man" in a
        # query, a tag such as "my man" would otherwise put its video first for every search
        # about a man.
        ignore = STOPWORDS | Searcher._common_words(con, qwords) if rows else STOPWORDS
        for vid, stored in rows:
            full, covered = tagmod.match_tags(tagmod.split_tags(stored), qwords, ignore)
            if covered:
                hits.append((0 if full else 1, -len(covered), vid))
        hits.sort()
        ranks: dict[int, int] = {}
        for rank, (_, _, vid) in enumerate(hits, 1):
            for (cid,) in con.execute("SELECT id FROM clips WHERE video_id=? ORDER BY idx", (vid,)):
                ranks[cid] = rank
            if len(ranks) >= TAG_CANDIDATES:
                break
        return ranks

    @staticmethod
    def _common_words(con: sqlite3.Connection, qwords: list[str]) -> frozenset[str]:
        """The query words found in more than `RARE_MAX_SHARE` of all clips (and in more than
        `RARE_MIN_CLIPS`), counted in the word index over transcript, on-screen text, caption,
        subjects and file name."""
        total = con.execute("SELECT count(*) FROM clips").fetchone()[0]
        limit = max(RARE_MIN_CLIPS, RARE_MAX_SHARE * total)
        common = set()
        for w in set(qwords) - STOPWORDS:
            term = '"' + w.replace('"', '""') + '"'
            try:
                n = con.execute("SELECT count(*) FROM clips_fts WHERE clips_fts MATCH ?",
                                (term,)).fetchone()[0]
            except sqlite3.OperationalError:
                continue
            if n > limit:
                common.add(w)
        return frozenset(common)

    def note_similarities(self, query: str, video_id: int) -> list[tuple[str, float]]:
        """(piece text, cosine with the query) for each piece of a video's notes: the numbers
        `notes.MIN_SIM` is calibrated against. Embeds and saves missing piece vectors."""
        qvec = self.query_vector(query)
        con, own = self._connect()
        try:
            return notemod.piece_similarities(con, video_id, qvec, self._query_vector, embed.DIMS)
        finally:
            if own:
                con.close()

    def _notes_ranking(self, con: sqlite3.Connection, query: str,
                       lang: str | None) -> tuple[dict[int, int], set[int]]:
        """(clip id -> rank, strong clip ids) for the clips of videos whose notes match the
        query by meaning or words (see the module docstring). One rank per video, shared by
        all its clips; the strong clips (meaning hit or full word hit) skip the relevance
        cutoff."""
        sql = ("SELECT v.id, v.notes FROM videos v WHERE v.notes IS NOT NULL AND v.notes != '' "
               "AND v.status='done' AND v.duplicate_of IS NULL AND v.missing=0")
        args: list = []
        if lang:
            sql += " AND (lower(v.speech_lang) = ? OR lower(v.text_lang) = ?)"
            args += [lang.lower()] * 2
        videos = con.execute(sql, args).fetchall()
        if not videos:
            return {}, set()
        pieces: dict[int, list[dict]] = {}
        qvec = None
        try:
            ids = ",".join(str(v["id"]) for v in videos)
            for r in con.execute(f"SELECT id, video_id, text, vec FROM note_pieces "
                                 f"WHERE video_id IN ({ids}) ORDER BY video_id, idx"):
                pieces.setdefault(r["video_id"], []).append(dict(r))
            qvec = self.query_vector(query)
            for rows in pieces.values():
                notemod.ensure_vectors(con, rows, self._query_vector, embed.DIMS)
        except Exception:  # noqa: BLE001  (no model: word matches still work)
            log.warning("could not embed notes for the notes retriever", exc_info=True)
            qvec = None
        qwords = tagmod.words(query)
        hits: list[tuple[int, int, float, int]] = []     # (partial only, not full, -cosine, video)
        strong: set[int] = set()
        for v in videos:
            full, partial = notemod.match_words(v["notes"], qwords, STOPWORDS)
            sim = (notemod.best_similarity(pieces.get(v["id"], []), qvec, embed.DIMS)
                   if qvec is not None else None)
            meaning = sim is not None and sim >= notemod.MIN_SIM
            if not (full or partial or meaning):
                continue
            if full or meaning:
                strong.add(v["id"])
            hits.append((0 if full or meaning else 1, 0 if full else 1,
                         -(sim if sim is not None else 0.0), v["id"]))
        hits.sort()
        ranks: dict[int, int] = {}
        strong_clips: set[int] = set()
        for rank, (_, _, _, vid) in enumerate(hits, 1):
            for (cid,) in con.execute("SELECT id FROM clips WHERE video_id=? ORDER BY idx", (vid,)):
                ranks[cid] = rank
                if vid in strong:
                    strong_clips.add(cid)
            if len(ranks) >= TAG_CANDIDATES:
                break
        return ranks, strong_clips

    def _confirmed_ranking(self, con: sqlite3.Connection, query: str,
                           lang: str | None) -> dict[int, int]:
        """Clip id -> rank for the confirmed clips of videos whose confirmed queries match this
        query (see `confirmed.match`); one rank per video, exact matches first. Stored queries
        without a vector are embedded and saved on the way."""
        sql = ("SELECT q.id, q.video_id, q.clip_id, q.clip_idx, q.query, q.norm, q.vec "
               "FROM confirmed_queries q JOIN videos v ON v.id = q.video_id "
               "WHERE v.status='done' AND v.duplicate_of IS NULL AND v.missing=0")
        args: list = []
        if lang:
            sql += " AND (lower(v.speech_lang) = ? OR lower(v.text_lang) = ?)"
            args += [lang.lower()] * 2
        rows = [dict(r) for r in con.execute(sql, args)]
        if not rows:
            return {}
        try:
            qvec = self._query_vector(query)
            for r in rows:
                if confmod.from_blob(r["vec"], embed.DIMS) is None:
                    r["vec"] = confmod.to_blob(self._query_vector(r["query"]))
                    con.execute("UPDATE confirmed_queries SET vec=? WHERE id=?", (r["vec"], r["id"]))
        except Exception:  # noqa: BLE001  (no model: exact matches still work)
            log.warning("could not embed queries for the confirmed retriever", exc_info=True)
            qvec = None
        ranks: dict[int, int] = {}
        seen: set[int] = set()
        for _, _, _, r in confmod.match(rows, confmod.norm(query), qvec, embed.DIMS):
            if r["video_id"] in seen:
                continue
            seen.add(r["video_id"])
            clips = [c[0] for c in con.execute(
                "SELECT id FROM clips WHERE video_id=? AND id=?", (r["video_id"], r["clip_id"] or -1))]
            if not clips and r["clip_idx"] is not None:
                clips = [c[0] for c in con.execute(
                    "SELECT id FROM clips WHERE video_id=? AND idx=?", (r["video_id"], r["clip_idx"]))]
            if not clips:
                clips = [c[0] for c in con.execute(
                    "SELECT id FROM clips WHERE video_id=? ORDER BY idx", (r["video_id"],))]
            for cid in clips:
                ranks[cid] = len(seen)
        return ranks

    @staticmethod
    def _confirmed_info(con: sqlite3.Connection, video_ids: list[int],
                        query: str) -> dict[int, tuple[bool, list[str]]]:
        """Per video: (confirmed for exactly this query, all its confirmed query texts)."""
        out: dict[int, tuple[bool, list[str]]] = {}
        if not video_ids:
            return out
        key = confmod.norm(query)
        q = ",".join("?" * len(video_ids))
        for r in con.execute(f"SELECT video_id, query, norm FROM confirmed_queries "
                             f"WHERE video_id IN ({q}) ORDER BY id", video_ids):
            exact, texts = out.get(r["video_id"], (False, []))
            out[r["video_id"]] = (exact or r["norm"] == key, texts + [r["query"]])
        return out

    @staticmethod
    def _gate(con: sqlite3.Connection, parts: list[tuple[str, bool]], word: list[int],
              tri: list[int], lang: str | None = None) -> tuple[list[int], list[int]]:
        """Keep only keyword hits that are strong: they match a quoted phrase of the query, or
        enough distinct terms (`required_coverage`). One MATCH per term and index, restricted
        to the candidate clips; a term counts once even if both indexes find it."""
        cands = sorted(set(word) | set(tri))
        if not cands:
            return word, tri
        need = required_coverage(len(parts))
        q = ",".join("?" * len(cands))
        matched: dict[int, set[int]] = {c: set() for c in cands}
        phrase: set[int] = set()
        for i, (term, is_phrase) in enumerate(parts):
            expr = match_expression([term])
            for table, min_chars in (("clips_fts", 1), ("clips_fts_tri", 3)):
                if len(term) < min_chars or not expr:
                    continue
                try:
                    rows = con.execute(f"SELECT rowid FROM {table} WHERE {table} MATCH ? "
                                       f"AND rowid IN ({q})", [expr, *cands]).fetchall()
                except sqlite3.OperationalError as e:
                    log.warning("coverage check failed for %r: %s", expr, e)
                    continue
                for (rid,) in rows:
                    matched[rid].add(i)
                    if is_phrase:
                        phrase.add(rid)
        ok = {c for c in cands if c in phrase or len(matched[c]) >= need}
        return [c for c in word if c in ok], [c for c in tri if c in ok]

    # ---- merge

    def _merge(self, vec: list[int], word: list[int], tri: list[int],
               subject: list[int] | None = None, tag: dict[int, int] | None = None,
               confirmed: dict[int, int] | None = None, action: list[int] | None = None,
               names: list[int] | None = None, notes: dict[int, int] | None = None,
               name_query: set[int] | frozenset[int] = frozenset()) -> list[Row]:
        rank_v = {c: i for i, c in enumerate(vec, 1)}
        rank_w = {c: i for i, c in enumerate(word, 1)}
        rank_t = {c: i for i, c in enumerate(tri, 1)}
        best = {c: min(rank_w.get(c, 10**9), rank_t.get(c, 10**9)) for c in rank_w.keys() | rank_t.keys()}
        order = sorted(best, key=lambda c: (best[c], rank_w.get(c, 10**9)))
        rank_k = {c: i for i, c in enumerate(order, 1)}
        rank_s = {c: i for i, c in enumerate(subject or [], 1)}
        rank_a = {c: i for i, c in enumerate(action or [], 1)}
        rank_n = {c: i for i, c in enumerate(names or [], 1)}
        rank_g = tag or {}
        rank_o = notes or {}
        rank_c = confirmed or {}
        rows = []
        for c in rank_v.keys() | rank_k.keys() | rank_s.keys() | rank_a.keys() | rank_n.keys() | rank_g.keys() | rank_o.keys() | rank_c.keys():
            names_weight = "name_query" if c in name_query else "names"
            score = sum(self.weights[weight] / (RRF_K + r[c]) for weight, r in
                        (("vector", rank_v), ("keyword", rank_k), ("subject", rank_s),
                         ("action", rank_a), (names_weight, rank_n), ("tag", rank_g),
                         ("notes", rank_o), ("confirmed", rank_c)) if c in r)
            rows.append(Row(c, score, {"vector": rank_v.get(c), "keyword": rank_k.get(c),
                                       "word": rank_w.get(c), "trigram": rank_t.get(c),
                                       "subject": rank_s.get(c), "action": rank_a.get(c), "names": rank_n.get(c),
                                       "tag": rank_g.get(c), "notes": rank_o.get(c),
                                       "confirmed": rank_c.get(c)}))
        rows.sort(key=lambda r: (-r.score, r.clip_id))
        return rows

    # ---- search

    def search(self, query: str, limit: int = 20, lang: str | None = None,
               all_matches: bool = False) -> list[VideoResult]:
        """Top `limit` videos for `query`, best clip first, optionally only for one language.

        Weak matches (see the module docstring) are left out unless `all_matches`."""
        self.last_used = time.time()
        self.timings = {}
        self.hidden = 0
        query = query.strip()
        if not query or limit <= 0:
            return []
        t0 = time.perf_counter()
        parts = query_parts(query)
        terms = [t for t, _ in parts]
        word_expr = match_expression(terms)
        tri_expr = match_expression(terms, min_chars=3)
        lang = lang.strip() if lang and lang.strip() else None

        t = time.perf_counter()
        vec = self._vector_ranking(query, lang)
        self.timings["vector"] = time.perf_counter() - t

        con, own = self._connect()
        try:
            t = time.perf_counter()
            if "keyword" in self.retrievers and self._keyword_on(query):
                word = self._fts_ranking(con, "clips_fts", word_expr, lang)
                tri = self._fts_ranking(con, "clips_fts_tri", tri_expr, lang)
                word, tri = self._gate(con, parts, word, tri)
            else:
                word, tri = [], []
            self.timings["keyword"] = time.perf_counter() - t

            t = time.perf_counter()
            subject = (self._subject_ranking(con, subject_terms(query), lang)
                       if "subject" in self.retrievers else [])
            self.timings["subject"] = time.perf_counter() - t

            t = time.perf_counter()
            action, strong = (self._action_ranking(con, query, lang)
                              if "action" in self.retrievers else ([], set()))
            self.timings["action"] = time.perf_counter() - t

            t = time.perf_counter()
            named, full_names = (self._names_ranking(con, query, lang)
                                 if "names" in self.retrievers else ([], set()))
            self.timings["names"] = time.perf_counter() - t

            t = time.perf_counter()
            tag = self._tag_ranking(con, query, lang) if "tag" in self.retrievers else {}
            self.timings["tag"] = time.perf_counter() - t

            t = time.perf_counter()
            notes, strong_notes = (self._notes_ranking(con, query, lang)
                                   if "notes" in self.retrievers else ({}, set()))
            self.timings["notes"] = time.perf_counter() - t

            t = time.perf_counter()
            confirmed = (self._confirmed_ranking(con, query, lang)
                         if "confirmed" in self.retrievers else {})
            self.timings["confirmed"] = time.perf_counter() - t

            name_query = self._name_query_clips(con, query, full_names)
            merged = self._merge(vec.ranked, word, tri, subject, tag, confirmed, action, named, notes,
                                 name_query)
            for r in merged:
                r.similarity = vec.sim(r.clip_id)
            if not all_matches:
                kept = [r for r in merged if self._relevant(r, vec.best, strong | full_names | strong_notes)]
                self.hidden = len(merged) - len(kept)
                merged = kept
            if self.reranker:
                merged = self.reranker(query, merged)
            results = self._group(con, merged, limit, word_expr, tri_expr, set(word), set(tri), query)
        finally:
            if own:
                con.close()
        self.timings["total"] = time.perf_counter() - t0
        self.last_used = time.time()
        return results

    def _keyword_on(self, query: str) -> bool:
        """Whether the keyword retriever takes part in this search (see `keyword_mode`)."""
        if self.keyword_mode == "always":
            return True
        return self.keyword_mode == "quoted" and has_quoted_phrase(query)

    def _relevant(self, row: Row, best: float | None, exempt: set[int] = frozenset()) -> bool:
        if row.ranks["keyword"] is not None or row.clip_id in exempt \
                or row.ranks.get("tag") is not None or row.ranks.get("confirmed") is not None \
                or row.similarity is None or best is None:
            return True
        return row.similarity >= self.min_similarity and row.similarity >= best - self.margin

    # ---- grouping and details

    def _group(self, con: sqlite3.Connection, merged: list[Row], limit: int, word_expr: str | None,
               tri_expr: str | None, word_hits: set[int], tri_hits: set[int],
               query: str = "") -> list[VideoResult]:
        if not merged:
            return []
        info = self._clip_info(con, [r.clip_id for r in merged])
        by_video: dict[int, list[Row]] = {}
        for row in merged:                      # already best-first
            if row.clip_id in info:
                by_video.setdefault(info[row.clip_id]["video_id"], []).append(row)
        top = list(by_video.items())[:limit]    # dicts keep first-seen (best clip) order
        dups = self._duplicates(con, [vid for vid, _ in top])
        near = self._possible_duplicates(con, [vid for vid, _ in top])
        conf = self._confirmed_info(con, [vid for vid, _ in top], query)

        results = []
        for vid, rows in top:
            best, rest = rows[0], rows[1:]
            c = info[best.clip_id]
            snippet, is_match = None, False
            if best.clip_id in word_hits:
                snippet = self._snippet(con, "clips_fts", word_expr, best.clip_id)
            if snippet is None and best.clip_id in tri_hits:
                snippet = self._snippet(con, "clips_fts_tri", tri_expr, best.clip_id)
            if snippet is not None:
                is_match = True
            else:
                snippet = _plain_snippet(c)
            thumb = None
            if c["thumb_path"]:
                thumb = str(self.sidecars / c["sha256"] / c["thumb_path"]) if self.sidecars \
                    else c["thumb_path"]
            results.append(VideoResult(
                video_id=vid, clip_id=best.clip_id, file_name=Path(c["path"]).name, path=c["path"],
                sha256=c["sha256"], start=c["start_s"], end=c["end_s"], caption=c["caption"],
                snippet=snippet, snippet_is_match=is_match, thumbnail=thumb,
                speech_lang=c["speech_lang"], text_lang=c["text_lang"],
                has_duplicates=bool(dups.get(vid)), duplicates=dups.get(vid, []),
                score=best.score, ranks=best.ranks, similarity=best.similarity,
                translation=c["translation"], subjects=subj.split_subjects(c["subjects"]),
                actions=actmod.split_actions(c["actions"]),
                names=namesmod.combined(c["names"], c["characters"],
                                        drawn=namesmod.looks_drawn(c["caption"], c["subjects"])),
                tags=tagmod.split_tags(c["tags"]), notes=c["notes"] or "",
                sound_notes=self._sound_notes(c),
                confirmed=conf.get(vid, (False, []))[0], confirmed_queries=conf.get(vid, (False, []))[1],
                possible_duplicates=near.get(vid, []),
                more_matches=[ClipHit(r.clip_id, info[r.clip_id]["start_s"], info[r.clip_id]["end_s"],
                                      r.score, r.ranks, r.similarity) for r in rest[:MORE_MATCHES]],
                more_total=len(rest)))
        return results

    @staticmethod
    def _clip_info(con: sqlite3.Connection, clip_ids: list[int]) -> dict[int, sqlite3.Row]:
        out: dict[int, sqlite3.Row] = {}
        for i in range(0, len(clip_ids), 500):
            part = clip_ids[i:i + 500]
            q = ",".join("?" * len(part))
            for r in con.execute(
                    "SELECT c.id, c.video_id, c.idx, c.start_s, c.end_s, c.transcript, c.translation, c.ocr_text, "
                    "c.caption, c.subjects, c.actions, c.names, c.characters, c.thumb_path, v.tags, v.notes, v.path, v.sha256, v.speech_lang, v.text_lang FROM clips c "
                    f"JOIN videos v ON v.id=c.video_id WHERE c.id IN ({q}) "
                    "AND v.status='done' AND v.duplicate_of IS NULL AND v.missing=0", part):
                out[r["id"]] = r
        return out

    def _sound_notes(self, c: sqlite3.Row) -> str:
        """The best clip's audio notes from its sidecar ('' without sidecars or an audio.json)."""
        if not self.sidecars:
            return ""
        try:
            return audio.load_notes(self.sidecars / c["sha256"]).get(c["idx"], "")
        except (OSError, ValueError):
            return ""

    @staticmethod
    def _duplicates(con: sqlite3.Connection, video_ids: list[int]) -> dict[int, list[dict]]:
        out: dict[int, list[dict]] = {}
        if not video_ids:
            return out
        q = ",".join("?" * len(video_ids))
        for r in con.execute(f"SELECT id, duplicate_of, path FROM videos WHERE duplicate_of IN ({q}) "
                             "AND missing=0 ORDER BY id", video_ids):
            out.setdefault(r["duplicate_of"], []).append({"video_id": r["id"], "path": r["path"]})
        return out

    @staticmethod
    def _possible_duplicates(con: sqlite3.Connection, video_ids: list[int]) -> dict[int, list[dict]]:
        """Flagged near-copies of each video (the other video of every visible flagged pair)."""
        out: dict[int, list[dict]] = {}
        if not video_ids:
            return out
        q = ",".join("?" * len(video_ids))
        for r in con.execute(
                "SELECT n.id, n.score, n.video_a, n.video_b, a.path AS path_a, b.path AS path_b "
                f"{neardup.VISIBLE_PAIRS} AND (n.video_a IN ({q}) OR n.video_b IN ({q})) "
                "ORDER BY n.score DESC", video_ids + video_ids):
            for mine, other, path in ((r["video_a"], r["video_b"], r["path_b"]),
                                      (r["video_b"], r["video_a"], r["path_a"])):
                if mine in video_ids:
                    out.setdefault(mine, []).append({"video_id": other, "path": path,
                                                     "score": r["score"], "pair_id": r["id"]})
        return out

    @staticmethod
    def _snippet(con: sqlite3.Connection, table: str, expr: str | None, clip_id: int) -> str | None:
        if not expr:
            return None
        try:
            row = con.execute(
                f"SELECT snippet({table}, -1, ?, ?, '…', ?) FROM {table} WHERE {table} MATCH ? "
                "AND rowid = ?", (HL_OPEN, HL_CLOSE, SNIPPET_TOKENS, expr, clip_id)).fetchone()
        except sqlite3.OperationalError:
            return None
        return " ".join(row[0].split()) if row and row[0] else None


def _plain_snippet(c: sqlite3.Row) -> str | None:
    text = c["transcript"] or c["ocr_text"] or c["caption"] or ""
    text = " ".join(text.split())
    if len(text) > SNIPPET_CHARS:
        text = text[:SNIPPET_CHARS].rstrip() + "…"
    return text or None
