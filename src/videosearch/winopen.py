"""Launching Windows programs from WSL: default player, VLC at a time, Explorer with a file selected.

Everything goes through `powershell.exe ... Start-Process`, and the file path (and the player
and start time) reach the script in environment variables listed in `WSLENV`, never inside
the script text. Reasons (found in the feasibility tests, see spec/archive/build-plan.md):
calling `explorer.exe /select,<path>` directly fails because WSL interop quotes the whole argument, calling `vlc.exe` directly
opens an extra console window, and the environment route keeps emoji, accents and quotes
in names intact. The scripts below are constants, so nothing a client sends can become code.

`Launcher` takes the process runner and the path converter as arguments, so tests can check
the exact command and environment without starting anything.
"""

from __future__ import annotations

import functools
import math
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

POWERSHELL = "powershell.exe"
WINDOWS_EXE_DIRS = ("/mnt/c/Windows/System32/WindowsPowerShell/v1.0", "/mnt/c/Windows/System32",
                    "/mnt/c/Windows")
ENV_PATH, ENV_EXE, ENV_START = "VS_PATH", "VS_EXE", "VS_START"
TIMEOUT = 30

# PowerShell: a backtick-quote is a literal double quote, so the path stays one argument
# even with spaces.
# Default app: explorer.exe given a file path opens it with the app registered for its type
# (the form confirmed to work in the feasibility tests).
SCRIPT_OPEN = 'Start-Process explorer.exe -ArgumentList ("`"" + $env:VS_PATH + "`"")'
SCRIPT_OPEN_WITH = ('Start-Process -FilePath $env:VS_EXE '
                    '-ArgumentList @(("`"" + $env:VS_PATH + "`""))')
# Explorer with the file selected, in front. `explorer.exe /select` alone has two problems:
# with a window on that folder already open it often brings that window up without selecting
# the file, and Windows lets only the program in front raise a window, so after the first
# time the window opens behind the browser with a flashing taskbar button. So: reuse a window
# already on the folder (or open one with /select and wait for it), select the file through
# the Shell API (select + deselect others + scroll into view + focus = 29), and raise the
# window; the Alt key tap first lets this background process do so.
SCRIPT_EXPLORER = r"""
$p = $env:VS_PATH
$dir = [IO.Path]::GetDirectoryName($p); $name = [IO.Path]::GetFileName($p)
Add-Type -Namespace VideoSearch -Name Win -MemberDefinition @'
[DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
[DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h, int c);
[DllImport("user32.dll")] public static extern bool IsIconic(IntPtr h);
[DllImport("user32.dll")] public static extern void keybd_event(byte v, byte s, uint f, UIntPtr e);
'@
$shell = New-Object -ComObject Shell.Application
function Find-Window {
  foreach ($w in @($shell.Windows())) {
    try { if ($w.Document.Folder.Self.Path -eq $dir) { return $w } } catch {}
  }
}
$w = Find-Window
if (-not $w) {
  Start-Process explorer.exe -ArgumentList ("/select,`"" + $p + "`"")
  for ($i = 0; $i -lt 50 -and -not $w; $i++) { Start-Sleep -Milliseconds 100; $w = Find-Window }
}
if ($w) {
  try { $item = $w.Document.Folder.ParseName($name); if ($item) { $w.Document.SelectItem($item, 29) } } catch {}
  $h = [IntPtr][long]$w.HWND
  if ([VideoSearch.Win]::IsIconic($h)) { [void][VideoSearch.Win]::ShowWindow($h, 9) }
  [VideoSearch.Win]::keybd_event(0x12, 0, 0, [UIntPtr]::Zero)
  [VideoSearch.Win]::keybd_event(0x12, 0, 2, [UIntPtr]::Zero)
  [void][VideoSearch.Win]::SetForegroundWindow($h)
}
"""
SCRIPT_VLC = ('Start-Process -FilePath $env:VS_EXE '
              '-ArgumentList @(("--start-time=" + $env:VS_START), ("`"" + $env:VS_PATH + "`""))')

_WINDOWS_PATH = re.compile(r"^[A-Za-z]:[\\/]|^\\\\")


_DRIVE_MOUNT = re.compile(r"^/mnt/([A-Za-z])(?:/(.*))?$")


def display_path(path: str) -> str:
    """The Windows form of a path, for showing to the user.

    `/mnt/<drive>/...` maps to `<DRIVE>:\\...` without a subprocess; other Linux paths go
    through `wslpath -w` (cached); if that fails, the path is returned unchanged."""
    if not path or _WINDOWS_PATH.match(path):
        return path
    m = _DRIVE_MOUNT.match(path)
    if m:
        return f"{m.group(1).upper()}:\\" + (m.group(2) or "").replace("/", "\\")
    return _converted(path)


@functools.lru_cache(maxsize=4096)
def _converted(path: str) -> str:
    try:
        return to_windows_path(path)
    except LaunchError:
        return path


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


def find_windows_exe(name: str) -> str:
    """Full path of a Windows program. Services started by systemd do not have the Windows
    folders on PATH (interop itself still works), so fall back to the standard locations."""
    found = shutil.which(name)
    if found:
        return found
    for folder in WINDOWS_EXE_DIRS:
        path = Path(folder) / name
        if path.is_file():
            return str(path)
    return name


def run_command(cmd: Command) -> None:
    argv = [find_windows_exe(cmd.argv[0]), *cmd.argv[1:]]
    try:
        r = subprocess.run(argv, env={**os.environ, **cmd.env}, capture_output=True,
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
