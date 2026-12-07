"""The Windows start shortcut: a `.bat` generated from the current WSL environment.

The file holds machine-specific values (distro, project folder, config path), so it is
generated on demand and never committed; `scripts/windows/videosearch-start.example.bat`
is the hand-editable template. The `.bat` starts the service in its own minimized console
window (WSL may stop a distro that has no attached `wsl.exe` session, so the service lives
exactly as long as that window), waits until `/api/status` answers, and opens the page.

Folder lookups (Start Menu, Desktop) take a resolver argument so tests never touch them.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Callable

BAT_NAME = "videosearch-start.bat"
MENU_NAME = "Video search.bat"
WAIT_SECONDS = 60
SERVICE_TITLE = "Video search service"

TEMPLATE = r"""@echo off
setlocal
rem Starts the video search service in WSL if needed, waits for it, opens the page.
rem Closing the minimized "{title}" window stops the service.
set "PORT={port}"
set "READY=http://127.0.0.1:%PORT%/api/status"

curl.exe -s -f -o NUL "%READY%" && goto open

echo Starting the video search service...
start "{title}" /min wsl.exe -d "{distro}" --cd "{project}" -- "{exe}" --config "{config}" serve --port {port}

set /a TRIES=0
:wait
curl.exe -s -f -o NUL "%READY%" && goto open
set /a TRIES+=1
if %TRIES% geq {wait} goto fail
timeout /t 1 /nobreak >nul
goto wait

:open
start "" "http://localhost:%PORT%/"
exit /b 0

:fail
echo.
echo The video search service did not answer within {wait} seconds.
echo Look at the minimized "{title}" window for the reason.
pause
exit /b 1
"""


class ShortcutError(Exception):
    """Message is safe to show."""


def _check(label: str, value: str) -> str:
    if not value or any(c in value for c in '"\r\n\0'):
        raise ShortcutError(f"{label} must be non-empty and contain no double quote or newline")
    return value.replace("%", "%%")   # batch files expand %...% even inside quotes


def render_bat(distro: str, project: str, config: str, port: int, exe: str | None = None) -> str:
    """The `.bat` text with LF line endings (`write_bat` converts to CRLF)."""
    if not 0 < port < 65536:
        raise ShortcutError(f"bad port {port}")
    project_q = _check("project folder", project)
    return TEMPLATE.format(
        title=SERVICE_TITLE, port=port, wait=WAIT_SECONDS, distro=_check("distro", distro),
        project=project_q, config=_check("config path", config),
        exe=_check("executable", exe or f"{project}/.venv/bin/videosearch"))


def write_bat(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="ascii" if text.isascii() else "utf-8", newline="") as f:
        f.write(text.replace("\r\n", "\n").replace("\n", "\r\n"))
    return path


def windows_folder(kind: str) -> Path:
    """A special folder of the Windows user as a WSL path: Programs (Start Menu), Desktop,
    MyDocuments or Startup (names of `[Environment]::GetFolderPath`)."""
    if kind not in ("Programs", "Desktop", "MyDocuments", "Startup"):
        raise ShortcutError(f"unknown folder {kind!r}")
    try:
        r = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
             f"[Environment]::GetFolderPath('{kind}')"],
            capture_output=True, text=True, timeout=30)
        win = r.stdout.strip()
        if r.returncode != 0 or not win:
            raise ShortcutError(f"could not look up the {kind} folder: {r.stderr.strip()[:200]}")
        w = subprocess.run(["wslpath", "-u", "--", win], capture_output=True, text=True,
                           timeout=10)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise ShortcutError(f"could not look up the {kind} folder: {e}") from e
    if w.returncode != 0 or not w.stdout.strip():
        raise ShortcutError(f"wslpath could not convert {win!r}")
    return Path(w.stdout.strip())


def generate(*, distro: str | None, project: Path, config: Path, port: int, data_dir: Path,
             out: Path | None = None, start_menu: bool = False, desktop: bool = False,
             resolver: Callable[[str], Path] = windows_folder,
             environ: dict[str, str] | None = None) -> list[Path]:
    """Write the `.bat` to `out` (default: the data folder) and/or Start Menu / Desktop."""
    distro = distro or (os.environ if environ is None else environ).get("WSL_DISTRO_NAME")
    if not distro:
        raise ShortcutError("not running under WSL ($WSL_DISTRO_NAME is not set); "
                            "give the distro with --distro")
    text = render_bat(distro, project.as_posix(), config.as_posix(), port)
    targets: list[Path] = []
    if out is not None or not (start_menu or desktop):
        targets.append((out or data_dir) / BAT_NAME)
    if start_menu:
        targets.append(resolver("Programs") / MENU_NAME)
    if desktop:
        targets.append(resolver("Desktop") / MENU_NAME)
    return [write_bat(t, text) for t in targets]
