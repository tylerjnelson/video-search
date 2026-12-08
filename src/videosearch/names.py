"""Named things in clips: characters, well-known people, games, shows, brands and logos.

Two ingest stages feed the search, each with its own model:

* `characters` (model group "tagger"): an image tagger gives per-frame probabilities for
  character tags ("zorblat_(quux_quest)"). A tag is kept when its best frame reaches
  `CHARACTER_MIN`. `normalize_tag` turns a tag into search names ("zorblat", "quux quest").
* `names` (model group "namer"): a 4-bit vision-language model is asked, from three still
  frames, to name what it is sure of. `parse_reply` cleans the reply.

The search side is `match_entries`: an entry matches a query fully when all its words occur as
whole words in the query (any order), partially when a multi-word entry shares one specific
word with it. On-screen text is not handled here: the OCR stage already covers it.

Both models are loaded lazily, so importing this module needs neither torch nor timm.
"""

from __future__ import annotations

import csv
import os
import re
from pathlib import Path

import numpy as np

from . import frames
from .tags import words

# transformers swaps in a downloaded kernel that needs a C compiler and fails at generate time;
# this must be set before transformers is first imported anywhere in the process.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

# --------------------------------------------------------------------------- characters

TAGGER_MODEL = "SmilingWolf/wd-eva02-large-tagger-v3"
TAGGER_FRAMES = 8
TAGGER_MAX_SIDE = 768
CHARACTER_CATEGORY = 4           # selected_tags.csv: 0 general, 4 character, 9 rating
CHARACTER_MIN = 0.85             # a character tag is kept when its best frame reaches this
STORE_MIN = 0.5                  # the sidecar keeps every character tag reaching this

_TRAILING_PAREN = re.compile(r"^(.*?)\s*\(([^()]*)\)\s*$")


def normalize_tag(tag: str) -> list[str]:
    """Search names for one tagger tag: underscores become spaces, lower case, escaped
    parentheses are unescaped. A trailing parenthesised qualifier is a series or disambiguator
    and becomes its own entry: "zorblat_(quux_quest)" -> ["zorblat", "quux quest"]. No
    duplicates, no commas, no empty entries."""
    text = tag.replace("\\(", "(").replace("\\)", ")").replace("_", " ").lower()
    qualifiers: list[str] = []
    while True:
        m = _TRAILING_PAREN.match(text)
        if not m:
            break
        text = m.group(1)
        qualifiers.append(m.group(2))
    out: list[str] = []
    for item in [text, *reversed(qualifiers)]:
        item = " ".join(item.replace(",", " ").split())
        if item and item not in out:
            out.append(item)
    return out


def summarise_characters(per_frame: dict[str, list[float]]) -> tuple[dict[str, dict], list[str]]:
    """(stored, kept) from per-frame probabilities of character tags.

    `stored` maps each tag whose best frame reaches `STORE_MIN` to its best probability and the
    number of frames above `STORE_MIN`; `kept` lists the tags reaching `CHARACTER_MIN`, best
    first (equal probabilities keep the order of `per_frame`)."""
    stored: dict[str, dict] = {}
    for tag, probs in per_frame.items():
        best = max(probs, default=0.0)
        if best >= STORE_MIN:
            stored[tag] = {"max": round(float(best), 4),
                           "frames": sum(1 for p in probs if p >= STORE_MIN)}
    kept = sorted((t for t, s in stored.items() if s["max"] >= CHARACTER_MIN),
                  key=lambda t: -stored[t]["max"])
    return stored, kept


# The tagger is trained on drawn images and can name a character for a real person in a similar
# outfit. The search uses its characters only when the clip's caption or subjects say the footage is drawn,
# animated or a game ("character" covers the captioner's "anime character" / "cartoon
# character" wording).
_DRAWN = re.compile(r"\b(anime|animat\w*|cartoon\w*|games?|gameplay|drawn|drawings?|"
                    r"illustrat\w*|comics?|manga|characters?|sprites?)\b", re.I)


def looks_drawn(caption: str | None, subjects: str | None) -> bool:
    """True when the clip's caption or subjects describe drawn, animated or game footage."""
    return bool(_DRAWN.search(f"{caption or ''} {subjects or ''}"))


def characters_from_tags(kept: list[str]) -> list[str]:
    """The deduplicated search names of the kept tags, in order."""
    out: list[str] = []
    for tag in kept:
        for name in normalize_tag(tag):
            if name not in out:
                out.append(name)
    return out


class Tagger:
    """The character tagger on the GPU (float16, about 1 GB). `tag` takes the BGR frames of a clip."""

    def __init__(self, device: str = "cuda"):
        import timm
        import torch
        from huggingface_hub import hf_hub_download

        self.torch = torch
        self.device = device
        model = timm.create_model(f"hf-hub:{TAGGER_MODEL}", pretrained=True)
        self.model = model.eval().to(device).half()
        self.transform = timm.data.create_transform(
            **timm.data.resolve_data_config(model.pretrained_cfg, model=model))
        with open(hf_hub_download(TAGGER_MODEL, "selected_tags.csv"), newline="",
                  encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.columns = [i for i, r in enumerate(rows) if int(r["category"]) == CHARACTER_CATEGORY]
        self.labels = [rows[i]["name"] for i in self.columns]

    def _prepare(self, bgr: np.ndarray):
        from PIL import Image

        img = Image.fromarray(bgr[:, :, ::-1])
        side = max(img.size)
        square = Image.new("RGB", (side, side), (255, 255, 255))
        square.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
        return self.transform(square)[[2, 1, 0]]       # the tagger expects BGR

    def tag(self, images: list[np.ndarray]) -> dict[str, list[float]]:
        """Per character tag, its probability in each frame, for tags reaching `STORE_MIN`
        in some frame."""
        torch = self.torch
        batch = torch.stack([self._prepare(img) for img in images]).to(self.device).half()
        with torch.inference_mode():
            probs = torch.sigmoid(self.model(batch).float())[:, self.columns].cpu().numpy()
        return {self.labels[j]: [float(p) for p in probs[:, j]]
                for j in range(probs.shape[1]) if probs[:, j].max() >= STORE_MIN}


def load_tagger(device: str = "cuda") -> Tagger:
    return Tagger(device)


def characters_clip(tagger, path: Path, start: float, end: float) -> dict[str, list[float]]:
    """Per-frame probabilities of the character tags found in one clip."""
    images = frames.clip_frames(path, start, end, TAGGER_FRAMES, TAGGER_MAX_SIDE)
    if not images:
        raise RuntimeError(f"no frames decoded for {start:.2f}-{end:.2f}s")
    return tagger.tag(images)


# --------------------------------------------------------------------------- names

NAMER_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
NAMER_FRAMES = 3
NAMER_MAX_SIDE = 1024
NAMER_MAX_NEW_TOKENS = 60
# The examples are made up on purpose: real names in the prompt would bias the reply.
NAMES_PROMPT = (
    "Name any specific, recognisable characters, real people, video games, shows, films, "
    "anime, brands or logos in this video, using their proper names (for example: 'Zorblat "
    "from Quux Quest', 'Flarn logo'). Only name what you are sure of. If nothing specific is "
    "recognisable, reply 'none'. Comma-separated, nothing else."
)
MAX_NAMES = 12
MAX_NAME_WORDS = 6

_SPLIT = re.compile(r"[,\n]+")
_QUOTES = " \t'\"`‘’“”.!?:;*-"
_FROM = re.compile(r"^(.+?)\s+from\s+(.+)$", re.IGNORECASE)
_NO_NAME = frozenset({"none", "n/a", "nothing", "no", "unknown"})
_URL = re.compile(r"https?:|www\.|://|\.(?:com|net|org|io|tv|gg|co)\b", re.IGNORECASE)


def _clean_name(text: str) -> str | None:
    """One name candidate, lower case and stripped, or None for something that is not a name:
    empty or "none", a hashtag or @mention, a URL, a handle (one word with an underscore or a dot)."""
    name = " ".join(text.split()).strip(_QUOTES).lower()
    if not name or name in _NO_NAME or name[0] in "@#" or _URL.search(name):
        return None
    if " " not in name and ("_" in name or "." in name):
        return None
    if len(name.split()) > MAX_NAME_WORDS:
        return None
    return name


def parse_reply(text: str | None) -> list[str]:
    """The names in the model's reply: comma-separated, lower case, without quotes or periods,
    without "none", hashtags, mentions, URLs and handles; "X from Y" gives "x" and "y"; no
    duplicates (the model sometimes loops), at most `MAX_NAMES`."""
    out: list[str] = []
    for item in _SPLIT.split(text or ""):
        item = item.strip(_QUOTES)
        if not item or item.lower() in _NO_NAME or item[0] in "@#":
            continue
        m = _FROM.match(item)
        for part in (m.groups() if m else (item,)):
            name = _clean_name(part)
            if name and name not in out:
                out.append(name)
    return out[:MAX_NAMES]


class Namer:
    """Qwen3-VL-8B in 4-bit on the GPU (about 7 GB). `name` takes the BGR frames of a clip."""

    def __init__(self, device: str = "cuda"):
        import torch
        import transformers
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

        transformers.logging.set_verbosity_error()
        transformers.logging.disable_progress_bar()
        self.torch = torch
        self.device = device
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            NAMER_MODEL, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=device,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16),
        ).eval()
        self.processor = AutoProcessor.from_pretrained(NAMER_MODEL)

    def name(self, images: list[np.ndarray], prompt: str = NAMES_PROMPT,
             max_new_tokens: int = NAMER_MAX_NEW_TOKENS) -> str:
        """The raw reply for a clip's frames, shown to the model as separate images."""
        from PIL import Image

        content = [{"type": "image", "image": Image.fromarray(img[:, :, ::-1])} for img in images]
        content.append({"type": "text", "text": prompt})
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.decode(out[0, inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True).strip()


def load_namer(device: str = "cuda") -> Namer:
    return Namer(device)


def names_clip(namer, path: Path, start: float, end: float) -> str:
    """The model's raw names reply for one clip (three still frames)."""
    images = frames.clip_frames(path, start, end, NAMER_FRAMES, NAMER_MAX_SIDE)
    if not images:
        raise RuntimeError(f"no frames decoded for {start:.2f}-{end:.2f}s")
    return namer.name(images)


# --------------------------------------------------------------------------- storage

def join_entries(entries: list[str]) -> str:
    """The stored form of `clips.names` and `clips.characters`: comma-separated, in order."""
    return ", ".join(entries)


def split_entries(stored: str | None) -> list[str]:
    return [e.strip() for e in (stored or "").split(",") if e.strip()]


def combined(names: str | None, characters: str | None, drawn: bool = True) -> list[str]:
    """The entries of both columns for display and matching, without duplicates. The tagger's
    characters count only when `drawn` (see `looks_drawn`)."""
    out: list[str] = []
    for entry in split_entries(names) + (split_entries(characters) if drawn else []):
        if entry not in out:
            out.append(entry)
    return out


# --------------------------------------------------------------------------- matching

# Words too common to identify anything: they never make a partial match, and an entry made of
# nothing else never matches.
GENERIC = frozenset({
    "the", "a", "an", "from", "logo", "game", "games", "video", "videos", "and", "of", "in", "on",
    "at", "to", "by", "for", "with", "man", "woman", "boy", "girl", "person", "people",
    "character", "characters", "show", "film", "movie", "anime", "brand",
})
MIN_PARTIAL_LEN = 3


class Match:
    """How a clip's entries fit a query: `full` entries matched in full, `covered` query word
    positions matched by full or partial matches."""

    __slots__ = ("full", "partial", "covered")

    def __init__(self) -> None:
        self.full = 0
        self.partial = 0
        self.covered: set[int] = set()

    def __bool__(self) -> bool:
        return bool(self.full or self.partial)


def match_entries(entries: list[str], query_words: list[str],
                  ignore: frozenset[str] | set[str] = frozenset()) -> Match:
    """Match a clip's name entries against a query given as its word list.

    An entry is a full match when all its words occur as whole words in the query, in any
    order ("zorblat quux" matches "quux zorblat dancing"). A multi-word entry that is not a full
    match is a partial one when it shares a word of at least `MIN_PARTIAL_LEN` letters with the
    query that is not in `GENERIC` or `ignore`. An entry of only generic words never matches."""
    m = Match()
    skip = GENERIC | set(ignore)
    present: dict[str, list[int]] = {}
    for i, w in enumerate(query_words):
        present.setdefault(w, []).append(i)
    for entry in entries:
        ew = words(entry)
        if not ew or all(w in skip for w in ew):
            continue
        if all(w in present for w in ew):
            m.full += 1
            for w in ew:
                m.covered.update(present[w])
        elif len(ew) > 1:
            shared = {w for w in ew if w in present and w not in skip and len(w) >= MIN_PARTIAL_LEN}
            if shared:
                m.partial += 1
                for w in shared:
                    m.covered.update(present[w])
    return m


def rank_key(m: Match) -> tuple[int, int, int, int]:
    """Sort key, best first: full matches before partial ones, then more matched entries, then
    more matched query words."""
    return (0 if m.full else 1, -m.full, -len(m.covered), -m.partial)
