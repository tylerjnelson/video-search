"""Clip actions: short "who does what" phrases ("dog running") and a mouth-movement check.

The actions stage asks the captioner model for a comma-separated list of subject + verb
phrases and, separately, whether anyone sings, talks or moves their mouth. This module turns
the replies into clean data and serves the search:

* `normalize_actions` cleans the actions reply (lower case, no quotes, numbering or periods,
  no duplicates, short phrases only, at most `MAX_ACTIONS`).
* `parse_mouth` reads the yes/no reply into `Mouth(yes, who)`, with `who` a canonical noun.
* `derive` adds a note from the mouth check and what the clip has (a transcript, music in the
  audio notes): "<who> singing along to music" or "<who> talking".
* `stem`, `phrase_parts` and `match_clip` are the search side: a phrase matches a query when
  its verb has the same stem as a query word, and strongly when its subject is a query noun.

Phrases are stored as written (the text "kitten playing" stays); the canonical subject
("cat") is worked out from the text when needed.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import NamedTuple

from .fsutil import read_json
from .subjects import canonical

MAX_ACTIONS = 5
MAX_WORDS = 6           # words per phrase; longer ones are descriptions, not actions
MIN_WORDS = 2           # subject + verb

_SPLIT = re.compile(r"[,;\n]+")
_LEADING = re.compile(r"^\s*(?:[-*•]+|\(?\d+[.)])\s*")   # "- ", "* ", "1. ", "2) "
_KEEP = re.compile(r"[^a-z0-9' -]")
_QUOTES = "'\"`‘’“”. !?:"


def _fold(text: str) -> str:
    return unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()


def normalize_actions(text: str | None) -> list[str]:
    """The action phrases in a model reply, in order: lower case, without quotes, periods or
    numbering, 2 to `MAX_WORDS` words each, no duplicates, at most `MAX_ACTIONS`."""
    out: list[str] = []
    for item in _SPLIT.split(text or ""):
        item = _LEADING.sub("", item)
        phrase = " ".join(_KEEP.sub(" ", _fold(item)).split()).strip(_QUOTES)
        phrase = " ".join(w.strip("'-") for w in phrase.split() if w.strip("'-"))
        if not MIN_WORDS <= len(phrase.split()) <= MAX_WORDS:
            continue
        if phrase not in out:
            out.append(phrase)
        if len(out) == MAX_ACTIONS:
            break
    return out


def join_actions(actions: list[str]) -> str:
    """The stored form: comma-separated, in order."""
    return ", ".join(actions)


def split_actions(stored: str | None) -> list[str]:
    """The list in a stored `clips.actions` value."""
    return [a.strip() for a in (stored or "").split(",") if a.strip()]


# --------------------------------------------------------------------------- stems

# Verb forms the suffix rules would get wrong, mapped to a plain form.
IRREGULAR = {
    "sang": "sing", "sung": "sing", "ran": "run", "ate": "eat", "eaten": "eat", "held": "hold",
    "sat": "sit", "stood": "stand", "swam": "swim", "swum": "swim", "flew": "fly", "flown": "fly",
    "fell": "fall", "fallen": "fall", "took": "take", "taken": "take", "gave": "give",
    "given": "give", "went": "go", "gone": "go", "threw": "throw", "thrown": "throw",
    "drank": "drink", "drunk": "drink", "wrote": "write", "written": "write", "rode": "ride",
    "ridden": "ride", "spoke": "speak", "spoken": "speak", "made": "make", "saw": "see",
    "seen": "see", "got": "get", "fought": "fight", "caught": "catch", "brought": "bring",
    "slept": "sleep", "began": "begin", "begun": "begin", "drove": "drive",
    "driven": "drive", "broke": "break", "broken": "break", "woke": "wake", "grew": "grow",
    "grown": "grow", "hid": "hide", "hidden": "hide", "lay": "lie", "sprang": "spring",
}
_NOT_VERBS = frozenset({"thing", "something", "anything", "everything", "nothing", "king",
                        "ring", "wing", "string", "spring", "evening", "morning", "ceiling",
                        "building", "painting", "clothing", "bring", "being"})


def _undouble(word: str) -> str:
    if len(word) >= 3 and word[-1] == word[-2] and word[-1] not in "lsz":
        return word[:-1]
    return word


@lru_cache(maxsize=4096)
def stem(word: str) -> str:
    """A crude verb stem so forms of one verb meet: sing, sings, singing, sang -> "sing";
    run, running, ran -> "run"; dance, dancing -> "danc". Not a real stemmer: only for
    comparing two words."""
    w = _fold(word).strip("'-")
    if w.endswith("'s"):
        w = w[:-2]
    base = IRREGULAR.get(w)
    if base:
        w = base
    elif len(w) > 4 and w.endswith("ing") and len(w) - 3 >= 3:
        w = _undouble(w[:-3])
    elif len(w) > 4 and w.endswith("ied"):
        w = w[:-3] + "y"
    elif len(w) > 4 and w.endswith("ed"):
        w = _undouble(w[:-2])
    elif len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us")):
        w = w[:-1]
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    return w


def query_stems(text: str, skip: frozenset[str] | set[str] = frozenset()) -> set[str]:
    """Stems of the words of a query (words in `skip` and words under 3 letters are left out)."""
    words = re.findall(r"[a-z']+", _fold(text))
    return {stem(w) for w in words if len(w) >= 3 and w not in skip}


_AUXILIARIES = frozenset({"being", "is", "are", "was", "were", "been"})
_PREPOSITIONS = frozenset({"in", "on", "at", "with", "of", "near", "by", "from", "and", "to"})


def _is_verb_form(word: str) -> bool:
    if word in IRREGULAR:
        return True
    if word in _NOT_VERBS:
        return False
    return (len(word) > 4 and word.endswith(("ing", "ed")))


@lru_cache(maxsize=4096)
def phrase_parts(phrase: str) -> tuple[str, str | None]:
    """(canonical subject, verb stem) of an action phrase: the verb is the first word after
    the subject that looks like one ("-ing", "-ed", an irregular form), else the second word;
    the subject is the words before it, up to a preposition ("man in a hat talking" -> man).
    The verb is None for a phrase without one."""
    words = phrase.lower().split()
    verb_at = next((i for i, w in enumerate(words) if i >= 1 and _is_verb_form(w)), None)
    if verb_at is None:
        verb_at = 1 if len(words) >= 2 else None
    if verb_at is None:
        return canonical(phrase), None
    subject = words[:verb_at]
    for i, w in enumerate(subject):
        if i >= 1 and w in _PREPOSITIONS:
            subject = subject[:i]
            break
    while len(subject) > 1 and subject[-1] in _AUXILIARIES:
        subject.pop()
    return canonical(" ".join(subject)), stem(words[verb_at])


def match_clip(phrases: list[str], stems: set[str], nouns: set[str]) -> tuple[int, int, bool]:
    """How a clip's action phrases fit a query: (matched phrases, position of the first
    matched one, strong). A phrase matches when its verb stem is in `stems`; it is strong
    when its subject also equals (or ends with) one of the canonical query `nouns`."""
    count, first, strong = 0, len(phrases), False
    for pos, phrase in enumerate(phrases):
        subject, verb = phrase_parts(phrase)
        if verb is None or verb not in stems:
            continue
        count += 1
        first = min(first, pos)
        if subject and any(subject == n or subject.endswith(" " + n) for n in nouns):
            strong = True
    return count, first, strong


def surface_forms(stems: set[str]) -> set[str]:
    """Irregular spellings (sang, ran, ate) that belong to one of `stems`, for a LIKE pre-filter."""
    return {form for form, base in IRREGULAR.items() if stem(base) in stems}


# --------------------------------------------------------------------------- mouth

class Mouth(NamedTuple):
    yes: bool
    who: str | None      # canonical noun ("cat", "person", "man"), None when unnamed


_WHO = re.compile(r"\b(?:the|a|an)\s+((?:[a-z']+\s?){1,4})")
_WHO_STOP = frozenset({
    "in", "on", "at", "is", "are", "was", "were", "appears", "seems", "moves", "moving", "singing",
    "talking", "speaking", "opens", "as", "that", "who", "which", "has", "have", "can", "does", "and",
    "with", "of", "looks", "to", "sings", "talks", "speaks", "seem", "appear", "opening", "shows", "show", "showing", "shown",
})
_WHO_VAGUE = frozenset({"video", "clip", "image", "footage", "scene", "frame", "mouth", "end",
                        "beginning", "background", "foreground", "camera", "screen"})


def parse_mouth(text: str | None) -> Mouth:
    """Read the reply to the mouth question: "yes, the cat is moving its mouth as if
    speaking." -> Mouth(True, "cat"); "Yes, the person in the video is talking." ->
    Mouth(True, "person"); "no" or anything else that does not start with yes -> Mouth(False, None)."""
    t = _fold(text or "").strip()
    m = re.match(r"^\W*yes\b", t)
    if not m:
        return Mouth(False, None)
    for found in _WHO.finditer(t[m.end():]):
        taken = []
        for w in found.group(1).split():
            if w in _WHO_STOP:
                break
            taken.append(w)
        who = canonical(" ".join(taken))
        if who and not _WHO_VAGUE & set(who.split()):
            return Mouth(True, who)
    return Mouth(True, None)


# --------------------------------------------------------------------------- derived notes

SPEECH_STEMS = frozenset({"talk", "speak", "sing", "say", "chat", "shout", "yell"})


def has_music(audio_clip: dict | None) -> bool:
    """The audio notes or tags of a clip (one entry of `audio.json`) mention music."""
    if not audio_clip:
        return False
    if "music" in (audio_clip.get("notes") or "").lower():
        return True
    for tag in audio_clip.get("tags") or []:
        name = tag.get("tag") if isinstance(tag, dict) else tag
        if isinstance(name, str) and "music" in name.lower():
            return True
    return False


def music_by_clip(sidecar_dir) -> dict[int, bool]:
    """Per clip index: does the audio sidecar mention music? ({} when `audio.json` is missing)."""
    path = sidecar_dir / "audio.json"
    if not path.exists():
        return {}
    return {int(i): has_music(c) for i, c in read_json(path).get("clips", {}).items()}


def derive(phrases: list[str], mouth: Mouth, transcript: str | None, music: bool) -> list[str]:
    """The phrases plus a note from the mouth check. A mouth that moves with no kept
    transcript and music in the audio gets "<who> singing along to music" (who defaults to
    "someone"); with a transcript it gets "<who> talking". Nothing is added when a phrase
    already says talking, speaking or singing, or when the mouth check is no."""
    out = list(phrases)
    if not mouth.yes:
        return out
    if any(phrase_parts(p)[1] in SPEECH_STEMS for p in out):
        return out
    who = mouth.who or "someone"
    if (transcript or "").strip():
        out.append(f"{who} talking")
    elif music:
        out.append(f"{who} singing along to music")
    return out
