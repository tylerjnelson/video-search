"""Launching Windows programs from WSL: default player, VLC at a time, Explorer with a file selected.

Everything goes through `powershell.exe ... Start-Process`, and the file path (and the player
and start time) reach the script in environment variables listed in `WSLENV`, never inside
the script text. Reasons (measured in Phase 0): calling `explorer.exe /select,<path>`
directly fails because WSL interop quotes the whole argument, calling `vlc.exe` directly
opens an extra console window, and the environment route keeps emoji, accents and quotes
in names intact. The scripts below are constants, so nothing a client sends can become code.

`Launcher` takes the process runner and the path converter as arguments, so tests can check
the exact command and environment without starting anything.
"""

from __future__ import annotations

import math
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

POWERSHELL = "powershell.exe"
ENV_PATH, ENV_EXE, ENV_START = "VS_PATH", "VS_EXE", "VS_START"
TIMEOUT = 30

# PowerShell: a backtick-quote is a literal double quote, so the path stays one argument
# even with spaces.
# Default app: explorer.exe given a file path opens it with the app registered for its type
# (the form confirmed to work in Phase 0).
SCRIPT_OPEN = 'Start-Process explorer.exe -ArgumentList ("`"" + $env:VS_PATH + "`"")'
SCRIPT_OPEN_WITH = ('Start-Process -FilePath $env:VS_EXE '
                    '-ArgumentList @(("`"" + $env:VS_PATH + "`""))')
SCRIPT_EXPLORER = 'Start-Process explorer.exe -ArgumentList ("/select,`"" + $env:VS_PATH + "`"")'
SCRIPT_VLC = ('Start-Process -FilePath $env:VS_EXE '
              '-ArgumentList @(("--start-time=" + $env:VS_START), ("`"" + $env:VS_PATH + "`""))')

_WINDOWS_PATH = re.compile(r"^[A-Za-z]:[\\/]|^\\\\")


class LaunchError(Exception):
    """The program could not be started (message is safe to show)."""


def to_windows_path(path: str) -> str:
    """`wslpath -w`: /mnt/c/... -> C:\\..., other Linux paths -> \\\\wsl$\\<distro>\\..."""
    try:
        r = subprocess.run(["wslpath", "-w", "--", path], capture_output=True, text=True,
                           timeout=10)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise LaunchError(f"wslpath failed: {e}") from e
    out = r.stdout.strip()
    if r.returncode != 0 or not out:
        raise LaunchError(f"wslpath could not convert the path: {r.stderr.strip()}")
    return out


@dataclass
class Command:
    argv: list[str]
    env: dict[str, str]


def run_command(cmd: Command) -> None:
    try:
        r = subprocess.run(cmd.argv, env={**os.environ, **cmd.env}, capture_output=True,
                           text=True, timeout=TIMEOUT)
    except FileNotFoundError:
        raise LaunchError(f"{cmd.argv[0]} not found (is Windows interop enabled?)") from None
    except subprocess.TimeoutExpired:
        raise LaunchError("the launcher did not finish in time") from None
    if r.returncode != 0:
        raise LaunchError(f"launcher failed (exit {r.returncode}): {r.stderr.strip()[:300]}")


class Launcher:
    def __init__(self, runner: Callable[[Command], None] = run_command,
                 converter: Callable[[str], str] = to_windows_path):
        self.runner = runner
        self.convert = converter

    def windows_path(self, path: str) -> str:
        return path if _WINDOWS_PATH.match(path) else self.convert(path)

    def _command(self, script: str, env: dict[str, str]) -> Command:
        # WSLENV lists the variables that cross into the Windows process.
        names = list(env)
        old = [n for n in os.environ.get("WSLENV", "").split(":") if n and n not in names]
        env = {**env, "WSLENV": ":".join(old + names)}
        return Command([POWERSHELL, "-NoProfile", "-NonInteractive", "-Command", script], env)

    def open_file(self, path: str, player: str = "default") -> None:
        """Open with the Windows default app, or with `player` (path to an executable)."""
        env = {ENV_PATH: self.windows_path(path)}
        if player and player != "default":
            env[ENV_EXE] = self.windows_path(player)
            self.runner(self._command(SCRIPT_OPEN_WITH, env))
        else:
            self.runner(self._command(SCRIPT_OPEN, env))

    def open_at(self, path: str, seconds: float, vlc: str) -> None:
        """Open in VLC starting at `seconds`."""
        if not math.isfinite(seconds) or seconds < 0:
            raise LaunchError("bad start time")
        env = {ENV_PATH: self.windows_path(path), ENV_EXE: self.windows_path(vlc),
               ENV_START: f"{seconds:.3f}".rstrip("0").rstrip(".")}
        self.runner(self._command(SCRIPT_VLC, env))

    def show_in_explorer(self, path: str) -> None:
        self.runner(self._command(SCRIPT_EXPLORER, {ENV_PATH: self.windows_path(path)}))
