from pathlib import Path

import pytest


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    """A config.toml whose folders all live under tmp_path."""
    path = tmp_path / "config.toml"
    path.write_text(
        '[folders]\n'
        'inbox = "videos/inbox"\n'
        'library = "videos/library"\n'
        'data = "data"\n'
        '\n'
        '[ingest]\n'
        'stable_seconds = 0\n'
        '\n'
        '[groups]\n'
        'enabled = false\n',
        encoding="utf-8",
    )
    return path


class FakeWhisper:
    """Stands in for the Whisper model so tests never load it onto the GPU."""

    def __init__(self, segments=(("Hello there.", 0.0, 0.8),), language="en", prob=0.95):
        self.segments = segments
        self.language = language
        self.prob = prob
        self.calls = 0

    def transcribe(self, audio, **kwargs):
        from types import SimpleNamespace as NS

        self.calls += 1
        segs = []
        for text, start, end in self.segments:
            words = text.split()
            step = (end - start) / max(len(words), 1)
            segs.append(NS(start=start, end=end, text=" " + text, words=[
                NS(start=start + i * step, end=start + (i + 1) * step, word=" " + w)
                for i, w in enumerate(words)
            ]))
        return iter(segs), NS(language=self.language, language_probability=self.prob)


class FakeSecondWhisper(FakeWhisper):
    """The second speech model: says what the main one says until a test sets its own output."""

    def __init__(self, main: FakeWhisper):
        self.main = main
        self.calls = 0

    def __getattr__(self, name):      # segments, language, prob: the main model's until set here
        if name in ("segments", "language", "prob"):
            return getattr(self.main, name)
        raise AttributeError(name)


class FakeBothModels:
    """`large-v3` loads as one object that transcribes like the main fake and translates like the translator."""

    def __init__(self, main: FakeWhisper, translator):
        self.main, self.translator = main, translator
        self.translated = False

    def transcribe(self, audio, **kwargs):
        if kwargs.get("task") == "translate":
            if not self.translated:   # the translator's `loads` counts the models used to translate
                self.translated = True
                self.translator.loads += 1
            return self.translator.transcribe(audio, **kwargs)
        return self.main.transcribe(audio, **kwargs)


class FakeTranslator:
    """Stands in for Whisper's translate task (the large model) so tests never load it."""

    def __init__(self, segments=(("Hello there.", 0.0, 0.8),)):
        self.segments = segments
        self.loads = 0
        self.calls = []  # keyword arguments of each transcribe call

    def transcribe(self, audio, **kwargs):
        from types import SimpleNamespace as NS

        self.calls.append(kwargs)
        segs = [NS(start=start, end=end, text=" " + text) for text, start, end in self.segments]
        return iter(segs), NS(language=kwargs.get("language"), language_probability=1.0)


@pytest.fixture(autouse=True)
def fake_whisper(monkeypatch, fake_translator, fake_whisper_second):
    """Default stages get a fake `large-v3` (the main speech model, also the translator) and a fake
    `large-v3-turbo` (the second speech model, same output unless a test sets it); tests can
    change their output."""
    fake = FakeWhisper()
    fake_whisper_second.main = fake

    def load(name=None):
        if name == "large-v3":
            return FakeBothModels(fake, fake_translator)
        return fake_whisper_second

    monkeypatch.setattr("videosearch.transcribe.load_model", load)
    return fake


@pytest.fixture
def fake_whisper_second():
    return FakeSecondWhisper(FakeWhisper())


@pytest.fixture
def fake_translator():
    return FakeTranslator()


class FakeReader:
    """Stands in for the OCR reader so stage tests never load the OCR models."""

    def __init__(self, texts=("When the meeting could have been an email",)):
        self.texts = texts
        self.calls = 0

    def start_file(self):
        pass

    def read(self, img):
        from videosearch.ocr import Line

        self.calls += 1
        return [Line(t, 0.99, [[0, 0], [10, 0], [10, 5], [0, 5]]) for t in self.texts]


@pytest.fixture(autouse=True)
def fake_reader(monkeypatch):
    """Default stages get a fake OCR reader; tests can change its output."""
    fake = FakeReader()
    monkeypatch.setattr("videosearch.ocr.Reader", lambda: fake)
    return fake


class FakeCaptioner:
    """Stands in for the caption model so tests never load it onto the GPU."""

    def __init__(self, text="A red square on a plain background."):
        self.text = text
        self.calls = []  # (number of frames, fps) per clip
        self.prompts = []  # (prompt, max_new_tokens) of calls that set their own
        self.text_calls = []  # (prompt, max_new_tokens) of text-only calls
        self.text_reply = "Someone greets another person."
        self.text_penalties = []  # repetition_penalty of each text-only call
        self.subjects_text = "cat, man"   # reply to the subjects prompt
        self.subject_calls = []  # (number of frames, fps) per clip of the subjects stage
        self.actions_text = "dog running, woman singing"   # reply to the actions prompt
        self.mouth_text = "no"                              # reply to the mouth prompt
        self.action_calls = []   # (number of frames, fps) per clip of the actions stage
        self.mouth_calls = []

    def caption(self, images, fps, prompt=None, max_new_tokens=None):
        if prompt is not None and prompt.startswith("List the main subjects"):
            self.subject_calls.append((len(images), fps))
            return self.subjects_text
        if prompt is not None and prompt.startswith("List up to 5 actions"):
            self.action_calls.append((len(images), fps))
            return self.actions_text
        if prompt is not None and prompt.startswith("Answer yes or no"):
            self.mouth_calls.append((len(images), fps))
            return self.mouth_text
        self.calls.append((len(images), fps))
        if prompt is not None or max_new_tokens is not None:
            self.prompts.append((prompt, max_new_tokens))
        return self.text

    def generate_text(self, prompt, max_new_tokens, repetition_penalty=None):
        self.text_calls.append((prompt, max_new_tokens))
        self.text_penalties.append(repetition_penalty)
        return self.text_reply


@pytest.fixture(autouse=True)
def fake_captioner(monkeypatch):
    """Default stages get a fake caption model; tests can change its output."""
    fake = FakeCaptioner()
    monkeypatch.setattr("videosearch.caption.load_model", lambda: fake)
    return fake


class FakeEmbedder:
    """Stands in for the embedding model: a hashed bag of words, so queries sharing
    words with a clip's text score higher. Records what each clip was given."""

    revision = "fake-rev"

    def __init__(self):
        self.calls = []  # (number of frames, fps, text) per clip

    @staticmethod
    def _vec(text: str):
        import hashlib

        import numpy as np

        v = np.zeros(2048, dtype=np.float32)
        for word in text.lower().split() or ["<empty>"]:
            seed = int.from_bytes(hashlib.sha256(word.encode()).digest()[:8], "little")
            v += np.random.default_rng(seed).normal(size=2048).astype(np.float32)
        return v / np.linalg.norm(v)

    def embed_clip(self, images, fps, text):
        self.calls.append((len(images), fps, text))
        return self._vec(text), False

    def embed_query(self, text):
        return self._vec(text)


@pytest.fixture(autouse=True)
def fake_embedder(monkeypatch):
    """Default stages get a fake embedding model; tests can inspect its calls."""
    fake = FakeEmbedder()
    monkeypatch.setattr("videosearch.embed.load_model", lambda device="cuda": fake)
    return fake


class FakeTagger:
    """Stands in for the AudioSet tagger: returns the same raw label probabilities for every clip."""

    def __init__(self, raw=None):
        self.raw = {"Speech": 0.9, "Laughter": 0.6, "Music": 0.1} if raw is None else raw
        self.calls = []  # number of samples per call

    def tag(self, audio):
        self.calls.append(len(audio))
        return dict(self.raw)


@pytest.fixture(autouse=True)
def fake_tagger(monkeypatch):
    """Default stages get a fake audio tagger; tests can change its output."""
    fake = FakeTagger()
    monkeypatch.setattr("videosearch.audio.load_tagger", lambda device="cuda": fake)
    return fake


class FakeCharacterTagger:
    """Stands in for the character tagger: the same per-frame probabilities for every clip."""

    def __init__(self, probs=None):
        # one tag clearly there (kept), one only suggested (stored, not kept)
        self.probs = {"zorblat_(quux_quest)": [0.95, 0.9, 0.4], "flarn_(quux_quest)": [0.6, 0.55, 0.1]} \
            if probs is None else probs
        self.calls = []  # number of frames per clip

    def tag(self, images):
        self.calls.append(len(images))
        return {k: list(v) for k, v in self.probs.items()}


@pytest.fixture(autouse=True)
def fake_character_tagger(monkeypatch):
    """Default stages get a fake character tagger; tests can change its output."""
    fake = FakeCharacterTagger()
    monkeypatch.setattr("videosearch.names.load_tagger", lambda device="cuda": fake)
    return fake


class FakeNamer:
    """Stands in for the names model: the same reply for every clip."""

    def __init__(self, reply="Zorblat from Quux Quest, Flarn logo", captioner=None):
        self.reply = reply
        self.calls = []  # number of frames per clip (names prompt)
        self.captioner = captioner  # its `text` is the reply to the caption prompt
        self.caption_calls = []  # (number of frames, prompt, max_new_tokens) per caption call

    def name(self, images, prompt=None, max_new_tokens=None):
        if prompt is not None and prompt.startswith("These are frames from one video clip"):
            self.caption_calls.append((len(images), prompt, max_new_tokens))
            # shown to the caption fake, whose `caption` tests may wrap (one call = one clip)
            return self.captioner.caption(images, None, prompt=prompt, max_new_tokens=max_new_tokens)
        self.calls.append(len(images))
        return self.reply


@pytest.fixture(autouse=True)
def fake_namer(monkeypatch, fake_captioner):
    """Default stages get a fake 8B model; tests can change its names reply. Its caption reply
    is `fake_captioner.text`."""
    fake = FakeNamer(captioner=fake_captioner)
    monkeypatch.setattr("videosearch.names.load_namer", lambda device="cuda": fake)
    return fake


@pytest.fixture(autouse=True)
def no_warm_up_after_jobs(monkeypatch):
    """The service loads the query model in a background thread after each job; tests that
    want it turn it back on (the thread would otherwise outlive the test)."""
    monkeypatch.setattr("videosearch.service.JobManager.warm_after_jobs", False)
