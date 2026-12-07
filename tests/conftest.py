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
        'stable_seconds = 0\n',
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


@pytest.fixture(autouse=True)
def fake_whisper(monkeypatch):
    """Default stages get a fake Whisper; tests can change its output."""
    fake = FakeWhisper()
    monkeypatch.setattr("videosearch.transcribe.load_model", lambda: fake)
    return fake
