"""Clip subjects: the main things in a clip as short, canonical common nouns.

The subjects stage asks the captioner model for a comma-separated list; `normalize_subjects`
turns that reply into a clean list (lower case, no articles, singular, one word for one
thing), and `canonical` maps a single word or phrase the same way, so a query word and a
stored subject meet at the same spelling ("kittens" and "tabby" both become "cat").
Both the stage and the search use this module.
"""

from __future__ import annotations

import re
import unicodedata

MAX_SUBJECTS = 5
MAX_WORDS = 3          # words per subject
MAX_CHARS = 30         # characters per subject

# One word (or phrase) for one thing. Kept small on purpose; children stay "child".
SYNONYMS = {
    "kitten": "cat", "kitty": "cat", "kittycat": "cat", "feline": "cat", "tabby": "cat",
    "puppy": "dog", "pup": "dog", "doggo": "dog", "doggy": "dog", "doggie": "dog",
    "pooch": "dog", "canine": "dog",
    "bunny": "rabbit",
    "birdie": "bird",
    "guy": "man", "gentleman": "man", "male": "man",
    "lady": "woman", "female": "woman",
    "kid": "child", "youngster": "child",
    "people": "person", "human": "person",
    "automobile": "car",
    "game": "video game", "videogame": "video game", "gameplay": "video game",
    "gaming": "video game",
}

# Plural forms that the suffix rules would get wrong.
IRREGULAR = {
    "men": "man", "women": "woman", "children": "child", "people": "person", "mice": "mouse",
    "geese": "goose", "feet": "foot", "teeth": "tooth", "wolves": "wolf", "knives": "knife",
    "leaves": "leaf", "shelves": "shelf", "lives": "life", "buses": "bus", "potatoes": "potato",
    "tomatoes": "tomato", "heroes": "hero", "movies": "movie", "cookies": "cookie",
    "zombies": "zombie", "selfies": "selfie", "hoodies": "hoodie", "smoothies": "smoothie",
    "pixies": "pixie", "rookies": "rookie", "series": "series", "species": "species",
    "news": "news", "lens": "lens", "canvas": "canvas", "christmas": "christmas",
    "gas": "gas", "chess": "chess", "bus": "bus", "minecraft": "minecraft",
}

# Words that name nothing in particular; a model reply made of these says nothing about the clip.
VAGUE = frozenset({
    "object", "main object", "thing", "item", "stuff", "scene", "action", "dialogue", "text",
    "text overlay", "lettering", "caption", "background", "footage", "video", "image", "clothing",
    "floor", "wall", "ceiling", "sky", "room", "hand", "view", "circular view",
})

_ARTICLES = frozenset({"a", "an", "the", "some", "two", "three", "four", "several", "many"})
_KEEP = re.compile(r"[^a-z0-9' -]")
_LEADING = re.compile(r"^\s*(?:[-*•]+|\(?\d+[.)])\s*")   # "- ", "* ", "1. ", "2) "
_SPLIT = re.compile(r"[,;\n]+")


def _singular_word(word: str) -> str:
    if word in IRREGULAR:
        return IRREGULAR[word]
    if len(word) <= 3 or not word.endswith("s"):
        return word
    if word.endswith(("ss", "us", "is", "ous")):
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("xes", "ches", "shes", "sses")):
        return word[:-2]
    return word[:-1]


def canonical(term: str) -> str:
    """The canonical spelling of a word or phrase: lower case, without punctuation and
    leading articles, last word singular, synonyms mapped ("Kittens" -> "cat"). Returns ""
    when nothing is left."""
    folded = unicodedata.normalize("NFKD", term.lower()).encode("ascii", "ignore").decode()
    text = _KEEP.sub(" ", folded.replace("_", " "))
    words = [w.strip("'-") for w in text.split()]
    words = [w for w in words if w]
    while words and words[0] in _ARTICLES:
        words.pop(0)
    if not words:
        return ""
    phrase = " ".join(words)
    if phrase in SYNONYMS:
        return SYNONYMS[phrase]
    words[-1] = _singular_word(words[-1])
    phrase = " ".join(words)
    return SYNONYMS.get(phrase, phrase)


def normalize_subjects(text: str | None) -> list[str]:
    """The canonical subjects in a model reply, in order, without duplicates: at most
    `MAX_SUBJECTS`, each up to `MAX_WORDS` words and `MAX_CHARS` characters. Numbering, bullets,
    articles, vague words and empty or over-long items are dropped."""
    out: list[str] = []
    for item in _SPLIT.split(text or ""):
        item = _LEADING.sub("", item)
        term = canonical(item)
        if not term or term in VAGUE or len(term) > MAX_CHARS or len(term.split()) > MAX_WORDS:
            continue
        if term not in out:
            out.append(term)
        if len(out) == MAX_SUBJECTS:
            break
    return out


def join_subjects(subjects: list[str]) -> str:
    """The stored form: comma-separated, in order."""
    return ", ".join(subjects)


def split_subjects(stored: str | None) -> list[str]:
    """The list in a stored `clips.subjects` value."""
    return [s.strip() for s in (stored or "").split(",") if s.strip()]
