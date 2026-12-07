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

# Broad categories: category -> the specific subjects that belong to it. Used by the grouping
# (groups.py) as a fallback folder when a specific subject has too few videos for its own folder.
# Plain data: add a subject to a tuple (canonical spelling, singular) or add a category. A
# category name is itself a subject ("video game", "person"). A subject can be in one category.
CATEGORIES: dict[str, tuple[str, ...]] = {
    "animal": (
        "cat", "dog", "bird", "fish", "frog", "rabbit", "pigeon", "seagull", "penguin", "parrot",
        "owl", "eagle", "duck", "chicken", "horse", "cow", "pig", "sheep", "goat", "mouse", "hamster",
        "guinea pig", "squirrel", "monkey", "bear", "lion", "tiger", "wolf", "fox", "deer",
        "elephant", "snake", "turtle", "lizard", "shark", "whale", "dolphin", "caracal", "kitten",
        "butterfly", "bee", "spider", "insect", "crab", "octopus", "otter", "raccoon", "hedgehog",
    ),
    "vehicle": (
        "car", "truck", "bus", "van", "taxi", "plane", "airplane", "helicopter", "jet", "train",
        "boat", "ship", "submarine", "motorcycle", "bicycle", "scooter", "tank", "tractor", "rocket",
        "spaceship", "wheelchair", "skateboard",
    ),
    "video game": (
        "minecraft", "fortnite", "roblox", "pokemon", "zelda", "mario", "sonic", "tetris",
        "smithing stone", "enemy", "boss", "game character", "player", "controller",
    ),
    "person": (
        "man", "woman", "child", "boy", "girl", "baby", "student", "teacher", "peasant", "police",
        "security guard", "soldier", "army", "singer", "chef", "doctor", "nurse",
        "athlete", "crowd", "group of person",
    ),
    "food": (
        "pizza", "burger", "cake", "bread", "pasta", "sushi", "fruit", "apple", "banana", "orange",
        "vegetable", "nut", "soup", "salad", "egg", "cheese", "meat", "rice", "noodle", "cookie",
        "ice cream", "chocolate", "candy", "fries", "sandwich", "coffee", "tea", "milk", "drink",
    ),
    "kitchenware": (
        "mug", "cup", "glass", "bowl", "plate", "bottle", "pan", "pot", "kettle", "knife", "fork",
        "spoon", "wine glass",
    ),
    "weapon": ("gun", "sword", "rifle", "pistol", "bow", "bomb", "missile"),
    "music": (
        "guitar", "piano", "drum", "violin", "tuba", "trumpet", "saxophone", "instrument", "band",
        "concert", "song",
    ),
    "sport": (
        "basketball", "football", "soccer", "tennis", "baseball", "golf", "boxing", "wrestling",
        "swimming", "skiing", "surfing", "gym", "workout", "race",
    ),
    "dance": ("dance", "dancer", "dancing", "choreography"),
    "clothing": ("jacket", "hat", "costume", "shirt", "dress", "shoe", "mask", "helmet", "coat", "glove"),
    "furniture": ("table", "chair", "couch", "bed", "lamp", "desk", "shelf", "bookshelf", "sofa"),
    "robot": ("gundam", "mecha", "android", "drone"),
    "plant": ("tree", "flower", "grass", "bush", "cactus", "leaf", "forest", "garden"),
    "building": ("house", "village", "castle", "bridge", "tower", "church", "city", "street", "building", "door", "window"),
}
_CATEGORY_OF = {s: c for c, subs in CATEGORIES.items() for s in subs}


def category_of(subject: str) -> str | None:
    """The broad category of a canonical subject: the category itself for a category name, the
    mapped one for a listed subject, else the category of its last word ("police car" -> vehicle),
    else None."""
    if subject in CATEGORIES:
        return subject
    if subject in _CATEGORY_OF:
        return _CATEGORY_OF[subject]
    words = subject.split()
    if len(words) > 1:
        return _CATEGORY_OF.get(words[-1])
    return None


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
