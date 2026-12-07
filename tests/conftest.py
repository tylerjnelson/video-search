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
