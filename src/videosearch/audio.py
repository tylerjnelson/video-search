"""Audio notes per clip: spoken language, speech rate, loudness and sound tags.

Nothing here is a model of meaning; it turns a few cheap measurements into short
plain words that can be added to text (an embedding input, a caption prompt):

* **Language**: the video's spoken language (from Whisper) as an English name.
* **Singing or speech**: when the tagger says the vocals are sung (see `is_sung`), they are
  described as "singing in <Language>" and no speech rate is computed.
* **Speech rate**: Whisper word timestamps inside the clip. Characters per second
  for Japanese, Chinese and Korean (no spaces between words), words per second for
  other languages, over the time actually covered by speech (words closer than
  `RUN_GAP_S` form one run; pauses are not counted). Mapped to slow / normal / fast
  / very fast with the per-family thresholds in `RATE_BANDS`. No label for little speech
  (under `MIN_SPEECH_S` of speech or `MIN_UNITS` words/characters), and "slow" needs
  `MIN_UNITS_SLOW`: short shouted lines with stretched words would read as "slow".
* **Loudness**: ffmpeg `ebur128` on the clip's audio: integrated loudness (LUFS),
  loudness range (LU) and the highest momentary loudness (400 ms window).
  quiet / normal / loud from the integrated value (`QUIET_LUFS`, `LOUD_LUFS`).
* **Energetic**: speech is present and the clip is shouted or very energetic: a
  shout, yell or scream tag; or a loud clip (above `LOUD_LUFS`) whose momentary peak
  reaches `PEAK_LUFS`; or fast speech whose peak reaches `FAST_PEAK_LUFS`. Only a
  heuristic.
* **Sound tags**: an AudioSet tagger (AST, BSD-3-Clause) run on 16 kHz mono
  windows of up to 10 s; the highest probability per label over the windows is
  kept. A curated subset of AudioSet labels is mapped to plain words (`TAG_WORDS`);
  generic ones (plain "Speech", "Inside, small room", noise) are dropped. Alarm-like and
  one-off sounds (`RARE_WORDS`: siren, explosion, gunshot, ...) need `RARE_THRESHOLD`
  instead of `TAG_THRESHOLD`, because the tagger gives them mid-range scores on speech
  and game sound effects.

`notes` joins them: `fast, excited speech in Japanese; loud; laughter`.
"""

from __future__ import annotations

import logging
import re
import subprocess
import unicodedata

import numpy as np

from .fsutil import read_json

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
TAGGER_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"   # BSD-3-Clause
WINDOW_S = 10.0           # the tagger's native input is about 10.24 s
MIN_WINDOW_S = 1.0        # a shorter tail window is dropped (unless it is all there is)
MIN_AUDIO_S = 0.5         # shorter clips are not tagged
TAG_THRESHOLD = 0.30      # AudioSet probability (sigmoid) a label needs to be kept
RARE_THRESHOLD = 0.50     # the same for alarm-like and one-off sounds (`RARE_WORDS`)
RAW_FLOOR = 0.05          # raw labels below this are not even returned by the tagger
MAX_TAGS = 5              # tags in the notes

# --------------------------------------------------------------------------- language

LANGUAGE_NAMES = {
    "en": "English", "ja": "Japanese", "zh": "Chinese", "yue": "Cantonese", "ko": "Korean",
    "es": "Spanish", "fr": "French", "de": "German", "it": "Italian", "pt": "Portuguese",
    "ru": "Russian", "ar": "Arabic", "hi": "Hindi", "tr": "Turkish", "pl": "Polish",
    "nl": "Dutch", "sv": "Swedish", "no": "Norwegian", "da": "Danish", "fi": "Finnish",
    "cs": "Czech", "el": "Greek", "he": "Hebrew", "hu": "Hungarian", "id": "Indonesian",
    "ms": "Malay", "th": "Thai", "vi": "Vietnamese", "uk": "Ukrainian", "ro": "Romanian",
    "bg": "Bulgarian", "ca": "Catalan", "fa": "Persian", "ur": "Urdu", "bn": "Bengali",
    "ta": "Tamil", "te": "Telugu", "sr": "Serbian", "hr": "Croatian", "sk": "Slovak",
    "sl": "Slovenian", "lt": "Lithuanian", "lv": "Latvian", "et": "Estonian", "tl": "Tagalog",
    "sw": "Swahili", "af": "Afrikaans", "is": "Icelandic", "cy": "Welsh", "la": "Latin",
}
CJK_LANGS = frozenset({"ja", "zh", "yue", "ko"})


def language_name(code: str | None) -> str | None:
    """English name of a language code; None for missing or "unknown"."""
    if not code or code.lower() == "unknown":
        return None
    code = code.lower()
    return LANGUAGE_NAMES.get(code, code)


# --------------------------------------------------------------------------- speech rate

# Upper bounds of "slow", "normal" and "fast" (anything above the last is "very fast").
# CJK: characters per second. Typical conversational Japanese is about 7-8 morae/s,
# about 5-6 written characters/s with kana and kanji mixed (so normal tops out at 6);
# Mandarin and Korean are close.
# Others: words per second. English conversation is about 2.5 words/s (150 wpm), 3.3 is
# 200 wpm (fast talker) and 4.2 is 250 wpm (auctioneer territory).
RATE_BANDS = {
    "cjk": (3.5, 6.0, 8.0),
    "other": (1.8, 3.3, 4.2),
}
RATE_LABELS = ("slow", "normal", "fast", "very fast")
RUN_GAP_S = 0.6           # words closer than this belong to one stretch of speech
MIN_SPEECH_S = 3.0        # less covered time than this: no rate (a short shout reads as "slow")
MIN_UNITS = 6             # fewer characters/words than this: no rate
MIN_UNITS_SLOW = 10       # "slow" needs this many: a few drawn-out words ("noooo") are not slow speech


def rate_family(lang: str | None) -> str:
    return "cjk" if (lang or "").lower() in CJK_LANGS else "other"


def rate_label(rate: float, family: str) -> str:
    for bound, label in zip(RATE_BANDS[family], RATE_LABELS):
        if rate < bound:
            return label
    return RATE_LABELS[-1]


def _is_unit_char(ch: str) -> bool:
    return unicodedata.category(ch)[0] in ("L", "N")


def count_units(words: list[str], lang: str | None) -> int:
    """Characters (CJK: letters and digits, no spaces or punctuation) or words."""
    if rate_family(lang) == "cjk":
        return sum(_is_unit_char(ch) for w in words for ch in w)
    text = "".join(words)
    return sum(any(_is_unit_char(ch) for ch in tok) for tok in text.split())


def clip_words(transcript: dict, start: float, end: float) -> list[dict]:
    """Transcript words whose midpoint falls inside the clip (same rule as the clip text)."""
    out = []
    for seg in transcript.get("segments") or []:
        if seg["end"] < start or seg["start"] > end:
            continue
        out.extend(w for w in seg.get("words") or []
                   if start <= (w["start"] + w["end"]) / 2 <= end)
    return out


def speech_runs(words: list[dict], gap: float = RUN_GAP_S) -> list[tuple[float, float]]:
    runs: list[list[float]] = []
    for w in sorted(words, key=lambda w: w["start"]):
        if runs and w["start"] - runs[-1][1] <= gap:
            runs[-1][1] = max(runs[-1][1], w["end"])
        else:
            runs.append([w["start"], w["end"]])
    return [(a, b) for a, b in runs]


def speech_rate(words: list[dict], lang: str | None) -> dict:
    """`{units, unit, covered_s, rate, label}`; `rate`/`label` None when there is too little
    speech to say anything (under `MIN_SPEECH_S` seconds or `MIN_UNITS` units)."""
    family = rate_family(lang)
    texts = [w["word"] for w in words]
    units = count_units(texts, lang)
    covered = sum(b - a for a, b in speech_runs(words))
    out = {"units": units, "unit": "chars" if family == "cjk" else "words",
           "covered_s": round(covered, 2), "rate": None, "label": None}
    if covered >= MIN_SPEECH_S and units >= MIN_UNITS:
        out["rate"] = round(units / covered, 2)
        label = rate_label(units / covered, family)
        out["label"] = None if label == "slow" and units < MIN_UNITS_SLOW else label
    return out


# --------------------------------------------------------------------------- loudness

QUIET_LUFS = -30.0        # integrated loudness below this: quiet
LOUD_LUFS = -16.0         # above this: loud (streaming platforms normalise to about -14)
PEAK_LUFS = -10.0         # momentary (400 ms) maximum at or above this counts as a peak
FAST_PEAK_LUFS = -12.0    # fast speech with a peak this high also counts as energetic
GATE_FLOOR = -70.0        # ebur128 reports this when nothing passes its absolute gate

_RE_I = re.compile(r"^\s*I:\s*(-?\d+(?:\.\d+)?|-inf)\s*LUFS\s*$", re.M)
_RE_LRA = re.compile(r"^\s*LRA:\s*(-?\d+(?:\.\d+)?)\s*LU\s*$", re.M)
_RE_M = re.compile(r"\bM:\s*(-?\d+(?:\.\d+)?)")


def parse_ebur128(stderr: str) -> dict | None:
    """Integrated loudness, loudness range and highest momentary loudness from ffmpeg's
    `ebur128` log, or None when the clip was silent (nothing above the gate)."""
    summary = stderr.rsplit("Summary:", 1)[-1]
    m_i, m_lra = _RE_I.search(summary), _RE_LRA.search(summary)
    if not m_i or not m_lra or m_i.group(1) == "-inf":
        return None
    integrated = float(m_i.group(1))
    frames = [float(x) for x in _RE_M.findall(stderr.rsplit("Summary:", 1)[0])]
    frames = [x for x in frames if x > -100]   # -120.7 is the "no signal yet" value
    if integrated <= GATE_FLOOR or not frames:
        return None
    return {"integrated": integrated, "lra": float(m_lra.group(1)), "max_momentary": max(frames)}


def measure_loudness(samples: np.ndarray) -> dict | None:
    """Run ffmpeg `ebur128` on 16 kHz mono float samples (fed through stdin)."""
    if samples.size < SAMPLE_RATE * 0.5:     # one momentary window needs 0.4 s
        return None
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", "1",
         "-i", "-", "-af", "ebur128", "-f", "null", "-"],
        input=pcm, capture_output=True, check=False, process_group=0)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg ebur128 failed: {proc.stderr.decode(errors='replace')[-300:]}")
    return parse_ebur128(proc.stderr.decode(errors="replace"))


def loudness_label(integrated: float) -> str:
    return "quiet" if integrated < QUIET_LUFS else "loud" if integrated > LOUD_LUFS else "normal"


# --------------------------------------------------------------------------- sound tags

# AudioSet label -> plain word. Several labels may share a word (the highest wins).
# Left out on purpose: plain Speech and its variants, Inside/Outside, Noise, Static,
# Silence, Wind noise, Sound effect and other labels that say nothing on their own.
_TAG_GROUPS = {
    "shouting": ["Shout", "Bellow", "Yell", "Battle cry", "Children shouting", "Whoop"],
    "screaming": ["Screaming"],
    "laughter": ["Laughter", "Giggle", "Belly laugh", "Chuckle, chortle"],
    "crying": ["Crying, sobbing", "Wail, moan"],
    "whispering": ["Whispering"],
    "singing": ["Singing", "Male singing", "Female singing", "Child singing"],
    "music": ["Music", "Pop music", "Hip hop music", "Rock music", "Electronic music", "Techno",
              "Electronic dance music", "Theme music", "Soundtrack music", "Video game music",
              "Jingle (music)", "Music for children", "Electronica", "Music of Asia",
              "Music of Latin America"],
    "guitar": ["Guitar"], "piano": ["Piano"], "drums": ["Drum kit", "Drum machine", "Drum"],
    "cheering": ["Cheering"], "applause": ["Applause", "Clapping"],
    "crowd": ["Crowd", "Hubbub, speech noise, speech babble", "Chatter"],
    "gasping": ["Gasp"], "coughing": ["Cough"], "sneezing": ["Sneeze"], "burping": ["Burping, eructation"],
    "farting": ["Fart"], "snoring": ["Snoring"], "whistling": ["Whistling", "Whistle"],
    "groaning": ["Groan", "Grunt"],
    "dog barking": ["Dog", "Bark"], "cat sounds": ["Cat", "Meow", "Caterwaul", "Hiss"],
    "pig sounds": ["Pig", "Oink"], "cow sounds": ["Cattle, bovinae", "Moo"],
    "horse sounds": ["Horse"], "rooster": ["Crowing, cock-a-doodle-doo"], "duck": ["Duck", "Quack"],
    "pigeon": ["Pigeon, dove"],
    "birds": ["Bird", "Bird vocalization, bird call, bird song", "Crow", "Bird flight, flapping wings"],
    "explosion": ["Explosion"], "gunshot": ["Gunshot, gunfire"], "bang": ["Bang", "Boom"],
    "siren": ["Siren", "Alarm", "Car alarm", "Alarm clock"], "doorbell": ["Doorbell"],
    "knocking": ["Knock"], "slamming": ["Slam"],
    "phone ringing": ["Telephone bell ringing", "Ringtone", "Telephone"],
    "car horn": ["Vehicle horn, car horn, honking"], "engine": ["Engine", "Engine starting"],
    "thunder": ["Thunder", "Thunderstorm"], "rain": ["Rain", "Rain on surface"],
    "whoosh": ["Whoosh, swoosh, swish"], "beeping": ["Beep, bleep", "Buzzer"],
    "boing": ["Boing"],
}
TAG_WORDS = {label: word for word, labels in _TAG_GROUPS.items() for label in labels}
SHOUT_WORDS = frozenset({"shouting", "screaming"})
# Sounds that are rare in ordinary clips and that the tagger over-reports on speech, game
# sound effects and music (measured: "Siren" 0.42 on a shouted line, "Gunshot" 0.33 on a
# game clip). They need `RARE_THRESHOLD`. Common ones (laughter, music, crowd, applause,
# screaming, cheering, singing, animals, body sounds) keep `TAG_THRESHOLD`.
RARE_WORDS = frozenset({"siren", "explosion", "gunshot", "bang", "doorbell", "knocking", "slamming",
                        "phone ringing", "car horn", "thunder", "beeping", "boing", "whoosh"})


def select_tags(raw: dict[str, float], threshold: float = TAG_THRESHOLD,
                rare_threshold: float = RARE_THRESHOLD) -> list[dict]:
    """Curated tags above `threshold` (`rare_threshold` for `RARE_WORDS`), best first:
    `{tag, label, score}` (the highest-scoring AudioSet label wins when several map to the
    same word)."""
    best: dict[str, tuple[float, str]] = {}
    for label, p in raw.items():
        word = TAG_WORDS.get(label)
        if word and p >= (max(threshold, rare_threshold) if word in RARE_WORDS else threshold) \
                and (word not in best or p > best[word][0]):
            best[word] = (p, label)
    ranked = sorted(best.items(), key=lambda kv: -kv[1][0])
    return [{"tag": w, "label": lab, "score": round(float(p), 3)} for w, (p, lab) in ranked]


def windows(audio: np.ndarray, size_s: float = WINDOW_S) -> list[np.ndarray]:
    """Consecutive windows of up to `size_s`; a tail under `MIN_WINDOW_S` is dropped
    unless it is the only window. Empty for audio under `MIN_AUDIO_S`."""
    size = int(size_s * SAMPLE_RATE)
    if audio.size < MIN_AUDIO_S * SAMPLE_RATE:
        return []
    out = [audio[i:i + size] for i in range(0, audio.size, size)]
    if len(out) > 1 and out[-1].size < MIN_WINDOW_S * SAMPLE_RATE:
        out.pop()
    return out


class Tagger:
    """AST fine-tuned on AudioSet (527 labels, sigmoid outputs). Not tied to speech."""

    def __init__(self, device: str = "cuda"):
        import torch
        import transformers
        from transformers import ASTFeatureExtractor, ASTForAudioClassification

        transformers.logging.set_verbosity_error()
        transformers.logging.disable_progress_bar()
        self.torch = torch
        self.device = device
        self.extractor = ASTFeatureExtractor.from_pretrained(TAGGER_MODEL)
        self.model = ASTForAudioClassification.from_pretrained(TAGGER_MODEL).to(device).eval()
        self.labels = [self.model.config.id2label[i] for i in range(len(self.model.config.id2label))]

    def tag(self, audio: np.ndarray) -> dict[str, float]:
        """Highest probability per AudioSet label over the windows (labels under `RAW_FLOOR`
        left out)."""
        wins = windows(audio)
        if not wins:
            return {}
        feats = self.extractor([w for w in wins], sampling_rate=SAMPLE_RATE, return_tensors="pt")
        with self.torch.inference_mode():
            logits = self.model(feats["input_values"].to(self.device)).logits
        probs = self.torch.sigmoid(logits.float()).max(dim=0).values.cpu().numpy()
        return {self.labels[i]: float(p) for i, p in enumerate(probs) if p >= RAW_FLOOR}


def load_tagger(device: str = "cuda") -> Tagger:
    return Tagger(device)


# --------------------------------------------------------------------------- notes

SPEECH_LABELS = ("Speech", "Male speech, man speaking", "Female speech, woman speaking",
                 "Child speech, kid speaking", "Conversation", "Narration, monologue")
SING_LABELS = ("Singing", "Male singing", "Female singing", "Child singing", "Choir", "Chant")
SUNG_MIN = 0.60           # "Music" or a singing label at least this strong ...
SUNG_SPEECH_RATIO = 0.5   # ... and the strongest speech label under this share of it


def is_sung(raw: dict[str, float]) -> bool:
    """The vocals are sung rather than spoken.

    Whisper transcribes lyrics as if they were speech, so a song would get a speech rate and
    "excited speech". The tagger tells them apart: sung when Music or a singing label is at
    least `SUNG_MIN` and the strongest speech label (`SPEECH_LABELS`) is under
    `SUNG_SPEECH_RATIO` of it. Speech over background music (commentary on a game, a voice over
    a beat) keeps both labels high and stays speech: measured Music 0.8-0.9 with Speech
    0.7-0.9 on those, against Music 0.94 and Speech under the 0.05 floor on a song."""
    sing = max([raw.get(k, 0.0) for k in SING_LABELS] + [raw.get("Music", 0.0)])
    speech = max(raw.get(k, 0.0) for k in SPEECH_LABELS)
    return sing >= SUNG_MIN and speech < SUNG_SPEECH_RATIO * sing


def is_energetic(speech: dict | None, tags: list[dict], loud: dict | None) -> bool:
    """Speech that is shouted or very energetic (heuristic, see the module docstring)."""
    if speech is None or speech.get("kind") == "singing":
        return False
    if any(t["tag"] in SHOUT_WORDS for t in tags):
        return True
    if not loud:
        return False
    if loud["integrated"] > LOUD_LUFS and loud["max_momentary"] >= PEAK_LUFS:
        return True
    return speech.get("label") in ("fast", "very fast") and loud["max_momentary"] >= FAST_PEAK_LUFS


def build_notes(language: str | None, speech: dict | None, loud_label: str | None,
                energetic: bool, tags: list[dict]) -> str:
    """One line, e.g. `fast, excited speech in Japanese; loud; laughter` (sung vocals:
    `singing in Japanese; loud; music`)."""
    parts = []
    sung = speech is not None and speech.get("kind") == "singing"
    if speech is not None:
        adj = []
        if speech.get("label") and speech["label"] != "normal":
            adj.append(speech["label"])
        if energetic:
            adj.append("excited")
        clause = "singing" if sung else (", ".join(adj) + " speech") if adj else "speech"
        parts.append(clause + (f" in {language}" if language else ""))
    if loud_label in ("quiet", "loud"):
        parts.append(loud_label)
    parts.extend(t["tag"] for t in tags[:MAX_TAGS] if not (sung and t["tag"] == "singing"))
    return "; ".join(parts)


def analyse_clip(tagger, samples: np.ndarray | None, transcript: dict, speech_lang: str | None,
                 start: float, end: float, loudness=measure_loudness) -> dict:
    """Everything `audio.json` holds for one clip. `samples` is the clip's 16 kHz mono audio
    (None when the file has no audio stream)."""
    language = language_name(speech_lang)
    words = clip_words(transcript, start, end)
    loud = loudness(samples) if samples is not None else None
    raw = tagger.tag(samples) if samples is not None and tagger is not None else {}
    speech = None
    if words:
        if is_sung(raw):
            speech = {"kind": "singing", "units": count_units([w["word"] for w in words], speech_lang),
                      "rate": None, "label": None}
        else:
            speech = {"kind": "speech", **speech_rate(words, speech_lang)}
    tags = select_tags(raw)
    energetic = is_energetic(speech, tags, loud)
    label = loudness_label(loud["integrated"]) if loud else None
    return {
        "language": language,
        "speech": speech,
        "loudness": ({**loud, "label": label} if loud else None),
        "energetic": energetic,
        "tags": tags,
        "notes": build_notes(language, speech, label, energetic, tags),
    }


def load_notes(sidecar_dir) -> dict[int, str]:
    """Audio notes per clip index from `<sidecar_dir>/audio.json` ({} when the file is missing)."""
    path = sidecar_dir / "audio.json"
    if not path.exists():
        return {}
    return {int(i): c.get("notes") or "" for i, c in read_json(path).get("clips", {}).items()}
