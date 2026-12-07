from pathlib import Path

import pytest

from videosearch.config import ENV_VAR, ConfigError, ensure_folders, load_config


def test_relative_paths_resolve_against_config_dir(config_file: Path, tmp_path: Path):
    cfg = load_config(config_file)
    assert cfg.folders.inbox == tmp_path / "videos/inbox"
    assert cfg.folders.library == tmp_path / "videos/library"
    assert cfg.folders.failed == tmp_path / "videos/inbox/_failed"
    assert cfg.folders.db_path == tmp_path / "data/library.db"
    assert cfg.ingest.stable_seconds == 0
    assert cfg.ingest.default_limit == 500  # default kept
    assert cfg.search.port == 8700


def test_env_var_lookup(config_file: Path, monkeypatch, tmp_path: Path):
    monkeypatch.setenv(ENV_VAR, str(config_file))
    monkeypatch.chdir(tmp_path.parent)
    assert load_config().source == config_file


def test_missing_file(tmp_path: Path, monkeypatch):
    monkeypatch.delenv(ENV_VAR, raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ConfigError, match="not found"):
        load_config()


@pytest.mark.parametrize(
    "body, message",
    [
        ('[folders]\ninbox = "a"\n', "missing: library"),
        ('[folders]\ninbox = "a"\nlibrary = "a"\n', "must be different"),
        ('[folders]\ninbox = "a"\nlibrary = "b"\n[ingest]\nlimit = 3\n', "unknown key"),
        ("[folders\n", "config.toml"),
    ],
)
def test_invalid_configs(tmp_path: Path, body: str, message: str):
    path = tmp_path / "config.toml"
    path.write_text(body, encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        load_config(path)


def test_example_config_parses(tmp_path: Path):
    example = Path(__file__).parents[1] / "config.example.toml"
    cfg = load_config(example)
    assert cfg.players.media_player == "default"
    assert cfg.players.vlc and cfg.players.vlc.endswith("vlc.exe")


def test_ensure_folders(config_file: Path):
    cfg = load_config(config_file)
    ensure_folders(cfg)
    for p in (cfg.folders.inbox, cfg.folders.library, cfg.folders.failed, cfg.folders.sidecars):
        assert p.is_dir()
