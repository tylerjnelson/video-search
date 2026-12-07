"""Settings loaded from config.toml (see config.example.toml).

Lookup order: the path given explicitly, then $VIDEOSEARCH_CONFIG, then
./config.toml. Relative paths inside the file are resolved against the
directory that contains it.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ENV_VAR = "VIDEOSEARCH_CONFIG"
KEYWORD_MODES = ("quoted", "always", "never")
FAILED_DIRNAME = "_failed"


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class Folders:
    inbox: Path
    library: Path
    data: Path

    @property
    def failed(self) -> Path:
        return self.inbox / FAILED_DIRNAME

    @property
    def db_path(self) -> Path:
        return self.data / "library.db"

    @property
    def sidecars(self) -> Path:
        return self.data / "sidecars"

    @property
    def logs(self) -> Path:
        return self.data / "logs"


@dataclass(frozen=True)
class Ingest:
    stable_seconds: int = 120
    default_limit: int = 500


@dataclass(frozen=True)
class Search:
    host: str = "127.0.0.1"
    port: int = 8700
    idle_unload_minutes: int = 15
    min_similarity: float = 0.30      # cosine floor for results without a strong keyword hit
    similarity_margin: float = 0.12   # ... and max distance below the query's best cosine
    keyword_weight: float = 0.5       # RRF weight of the keyword retriever (vector is 1.0)
    keyword_mode: str = "quoted"      # when the keyword retriever takes part: quoted | always | never


@dataclass(frozen=True)
class Duplicates:
    near_threshold: float = 0.90            # video-level similarity from which two videos are flagged
    near_min_duration_ratio: float = 0.5    # shorter / longer duration; below it never flagged


@dataclass(frozen=True)
class Players:
    media_player: str = "default"
    vlc: str | None = None


@dataclass(frozen=True)
class Config:
    folders: Folders
    ingest: Ingest = field(default_factory=Ingest)
    search: Search = field(default_factory=Search)
    players: Players = field(default_factory=Players)
    duplicates: Duplicates = field(default_factory=Duplicates)
    source: Path | None = None


def find_config(explicit: str | os.PathLike | None = None) -> Path:
    if explicit:
        path = Path(explicit)
    elif os.environ.get(ENV_VAR):
        path = Path(os.environ[ENV_VAR])
    else:
        path = Path.cwd() / "config.toml"
    if not path.is_file():
        raise ConfigError(
            f"config file not found: {path} "
            "(copy config.example.toml to config.toml and edit it)"
        )
    return path


def _section(raw: dict, name: str) -> dict:
    value = raw.get(name, {})
    if not isinstance(value, dict):
        raise ConfigError(f"[{name}] must be a table")
    return value


def _known(cls, values: dict, section: str) -> dict:
    allowed = set(cls.__dataclass_fields__)
    unknown = set(values) - allowed
    if unknown:
        raise ConfigError(f"unknown key(s) in [{section}]: {', '.join(sorted(unknown))}")
    return values


def load_config(explicit: str | os.PathLike | None = None) -> Config:
    path = find_config(explicit).resolve()
    with path.open("rb") as f:
        try:
            raw = tomllib.load(f)
        except tomllib.TOMLDecodeError as e:
            raise ConfigError(f"{path}: {e}") from e

    base = path.parent

    def resolve(p: str) -> Path:
        q = Path(p).expanduser()
        return q if q.is_absolute() else (base / q).resolve()

    folders_raw = _section(raw, "folders")
    missing = {"inbox", "library"} - set(folders_raw)
    if missing:
        raise ConfigError(f"[folders] is missing: {', '.join(sorted(missing))}")
    _known(Folders, folders_raw, "folders")
    folders = Folders(
        inbox=resolve(folders_raw["inbox"]),
        library=resolve(folders_raw["library"]),
        data=resolve(folders_raw.get("data", "./data")),
    )
    if folders.inbox == folders.library:
        raise ConfigError("[folders] inbox and library must be different folders")

    search = Search(**_known(Search, _section(raw, "search"), "search"))
    if search.keyword_mode not in KEYWORD_MODES:
        raise ConfigError(f"[search] keyword_mode must be one of {', '.join(KEYWORD_MODES)}; "
                          f"got {search.keyword_mode!r}")
    dups = Duplicates(**_known(Duplicates, _section(raw, "duplicates"), "duplicates"))
    if not 0.0 < dups.near_threshold <= 1.0:
        raise ConfigError(f"[duplicates] near_threshold must be in (0, 1]; got {dups.near_threshold!r}")
    if not 0.0 <= dups.near_min_duration_ratio <= 1.0:
        raise ConfigError("[duplicates] near_min_duration_ratio must be between 0 and 1; "
                          f"got {dups.near_min_duration_ratio!r}")
    return Config(
        folders=folders,
        ingest=Ingest(**_known(Ingest, _section(raw, "ingest"), "ingest")),
        search=search,
        players=Players(**_known(Players, _section(raw, "players"), "players")),
        duplicates=dups,
        source=path,
    )


def ensure_folders(cfg: Config) -> None:
    """Create any missing folders (inbox, library, _failed, data dirs)."""
    for p in (
        cfg.folders.inbox,
        cfg.folders.library,
        cfg.folders.failed,
        cfg.folders.data,
        cfg.folders.sidecars,
        cfg.folders.logs,
    ):
        p.mkdir(parents=True, exist_ok=True)
