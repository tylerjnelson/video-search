"""Autostart: the service starts at Windows login and WSL is kept running.

Two parts.

* Linux (default): a systemd user unit (`~/.config/systemd/user/videosearch.service`) that
  runs `videosearch serve`, enabled, plus user lingering so the user manager starts at boot
  without a login session.
* Windows (optional, `install --wsl-at-login`; generic "start WSL at login", not specific to
  this project): systemd services do not keep a WSL instance alive; the distro stops shortly
  after the last process started from Windows exits. So a shortcut "Start WSL.lnk" in the
  Startup folder runs `conhost.exe --headless wsl.exe -d "<distro>" --exec sleep infinity`
  (no console window, no admin rights, no script file). It is created only if no Startup
  shortcut keeping the distro running exists, and `remove` leaves it alone unless asked,
  since other WSL services may rely on it. It can also be made by hand (see the README,
  Autostart section).

Only the web service starts: no ingest, and no model is loaded until the first search.
Every command runner and folder lookup is injectable, so tests touch no real folder,
systemd or Windows.
"""

from __future__ import annotations

import getpass
import os
import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .shortcut import ShortcutError, windows_folder
from .winopen import LaunchError, to_windows_path

UNIT_NAME = "videosearch.service"
LNK_NAME = "Start WSL.lnk"
TIMEOUT = 60

# Constant PowerShell scripts; paths and names arrive in environment variables listed in WSLENV.
_ARGS = "'--headless wsl.exe -d \"' + $env:VS_DISTRO + '\" --exec sleep infinity'"
PS_MAKE_LNK = (
    "$s = (New-Object -ComObject WScript.Shell).CreateShortcut($env:VS_LNK); "
    "$s.TargetPath = Join-Path $env:SystemRoot 'System32\\conhost.exe'; "
    f"$s.Arguments = {_ARGS}; "
    "$s.WindowStyle = 7; "
    "$s.Description = 'Starts WSL at login and keeps it running so systemd services work'; "
    "$s.Save()")
PS_START = f"Start-Process -FilePath conhost.exe -WindowStyle Hidden -ArgumentList ({_ARGS})"
# Names of the Startup shortcuts whose arguments keep this distro running (any file name).
PS_FIND_LNK = (
    "Get-ChildItem -LiteralPath $env:VS_STARTUP -Filter *.lnk -ErrorAction SilentlyContinue | "
    "ForEach-Object { $a = (New-Object -ComObject WScript.Shell).CreateShortcut($_.FullName)"
    ".Arguments; if ($a.Contains('sleep infinity') -and $a.Contains($env:VS_DISTRO)) "
    "{ $_.Name } }")
# The running keep-alive: wsl.exe with `--exec sleep infinity` for this distro, and the
# headless conhost that hosts it.
_PS_FIND = ("Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -and "
            "$_.CommandLine.Contains('sleep infinity') -and $_.CommandLine.Contains($env:VS_DISTRO) "
            "-and $_.Name -in 'wsl.exe','conhost.exe' }")
PS_RUNNING = f"@({_PS_FIND}).Count"
PS_STOP = f"{_PS_FIND} | ForEach-Object {{ Stop-Process -Id $_.ProcessId -Force }}"


class AutostartError(Exception):
    """Message is safe to show."""


@dataclass
class Result:
    returncode: int
    stdout: str = ""
    stderr: str = ""


Runner = Callable[[list[str], "dict[str, str] | None"], Result]


def run_process(argv: list[str], env: dict[str, str] | None = None) -> Result:
    try:
        r = subprocess.run(argv, env={**os.environ, **(env or {})}, capture_output=True,
                           text=True, timeout=TIMEOUT)
    except (OSError, subprocess.TimeoutExpired) as e:
        return Result(127, "", f"{argv[0]}: {e}")
    return Result(r.returncode, r.stdout, r.stderr)


def probe_status(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=2) as r:
            return r.status == 200
    except (OSError, ValueError):
        return False


# ------------------------------------------------------------------ file texts

def _systemd_quote(value: str) -> str:
    """One word of an ExecStart= line (spaces, quotes, backslashes and % are special)."""
    v = value.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%").replace("$", "$$")
    return f'"{v}"' if any(c in value for c in ' \t"\\\'') or v != value else v


def render_unit(project: str, config: str, exe: str | None = None) -> str:
    exe = exe or f"{project}/.venv/bin/videosearch"
    for label, v in (("project", project), ("config", config), ("executable", exe)):
        if not v.startswith("/") or "\n" in v:
            raise AutostartError(f"{label} path must be absolute: {v!r}")
    return (
        "[Unit]\n"
        "Description=Video search service (local web page and API)\n"
        "\n"
        "[Service]\n"
        f"WorkingDirectory={_systemd_quote(project)}\n"
        f"ExecStart={_systemd_quote(exe)} --config {_systemd_quote(config)} serve\n"
        "Restart=on-failure\n"
        "RestartSec=5\n"
        "\n"
        "[Install]\n"
        "WantedBy=default.target\n")


def check_distro(distro: str) -> str:
    if not distro or any(c in distro for c in '"\r\n\0'):
        raise AutostartError("the distro name must be non-empty and contain no double quote")
    return distro


# ------------------------------------------------------------------ the two sides

class Autostart:
    def __init__(self, *, runner: Runner = run_process,
                 resolver: Callable[[str], Path] = windows_folder,
                 to_win: Callable[[str], str] = to_windows_path,
                 environ: dict[str, str] | None = None,
                 unit_dir: Path | None = None,
                 project: Path | None = None,
                 user: str | None = None,
                 probe: Callable[[int], bool] = probe_status,
                 say: Callable[[str], None] = print):
        self.run, self.resolver, self.to_win = runner, resolver, to_win
        self.environ = dict(os.environ if environ is None else environ)
        self.unit_dir = unit_dir or Path.home() / ".config" / "systemd" / "user"
        self.project = project or Path(__file__).resolve().parents[2]
        self.user = user or getpass.getuser()
        self.probe, self.say = probe, say

    # -- helpers
    @property
    def unit_path(self) -> Path:
        return self.unit_dir / UNIT_NAME

    def distro(self) -> str:
        d = self.environ.get("WSL_DISTRO_NAME")
        if not d:
            raise AutostartError("not running under WSL ($WSL_DISTRO_NAME is not set); "
                                 "autostart is only for the WSL setup")
        return d

    def startup_folder(self) -> Path:
        try:
            return self.resolver("Startup")
        except ShortcutError as e:
            raise AutostartError(str(e)) from None

    def _ps(self, script: str, env: dict[str, str]) -> Result:
        wslenv = [n for n in self.environ.get("WSLENV", "").split(":") if n and n not in env]
        env = {**env, "WSLENV": ":".join(wslenv + list(env))}
        return self.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                        env)

    def _win(self, path: Path) -> str:
        try:
            return self.to_win(str(path))
        except LaunchError as e:
            raise AutostartError(str(e)) from None

    def _ps_env(self, distro: str, startup: Path, lnk: Path | None = None) -> dict[str, str]:
        env = {"VS_STARTUP": self._win(startup), "VS_DISTRO": check_distro(distro)}
        if lnk is not None:
            env["VS_LNK"] = self._win(lnk)
        return env

    def _lnks(self, env: dict[str, str]) -> list[str] | None:
        """Startup shortcuts that keep the distro running (None if PowerShell failed)."""
        r = self._ps(PS_FIND_LNK, env)
        if r.returncode != 0:
            return None
        return [x.strip() for x in r.stdout.splitlines() if x.strip()]

    def _running(self, env: dict[str, str]) -> str | None:
        r = self._ps(PS_RUNNING, env)
        return r.stdout.strip() if r.returncode == 0 else None

    def _systemctl(self, *args: str) -> Result:
        return self.run(["systemctl", "--user", *args], None)

    def _need(self, r: Result, what: str) -> None:
        if r.returncode != 0:
            raise AutostartError(f"{what} failed: {(r.stderr or r.stdout).strip()[:300]}")

    def linger(self) -> bool:
        r = self.run(["loginctl", "show-user", self.user, "-p", "Linger", "--value"], None)
        return r.returncode == 0 and r.stdout.strip() == "yes"

    # -- install
    def install(self, config: Path | None, port: int, wsl_at_login: bool = False) -> None:
        distro = check_distro(self.distro())
        if config is None or not config.is_file():
            raise AutostartError("no config file found; give one with --config")
        config = config.resolve()
        exe = self.project / ".venv" / "bin" / "videosearch"
        if not exe.is_file():
            raise AutostartError(f"{exe} not found (run `uv sync` in the project folder)")
        unit = render_unit(self.project.as_posix(), config.as_posix(), exe.as_posix())
        startup = self.startup_folder() if wsl_at_login else None   # fail before changing anything

        self.unit_dir.mkdir(parents=True, exist_ok=True)
        self.unit_path.write_text(unit, encoding="utf-8")
        self.say(f"wrote {self.unit_path}")
        self._need(self._systemctl("daemon-reload"), "systemctl --user daemon-reload")
        self._need(self._systemctl("enable", "--now", UNIT_NAME), f"enabling {UNIT_NAME}")
        self.say(f"{UNIT_NAME} enabled and started")
        if self.linger():
            self.say("lingering already on")
        else:
            r = self.run(["loginctl", "enable-linger", self.user], None)
            if r.returncode != 0:
                raise AutostartError(
                    "could not turn on lingering for your user "
                    f"({(r.stderr or r.stdout).strip()[:200]}); run `loginctl enable-linger "
                    f"{self.user}` yourself (it may need administrator rights), then run "
                    "`autostart install` again")
            self.say("lingering turned on (the user service starts at boot without a login)")
        self.say(f"logs: journalctl --user -u {UNIT_NAME}")
        if startup is None:
            self.say("WSL itself is not started at Windows login by this; use "
                     "`autostart install --wsl-at-login` or make the shortcut by hand "
                     "(see the README, Autostart section)")
            return

        lnk = startup / LNK_NAME
        env = self._ps_env(distro, startup, lnk)
        found = self._lnks(env)
        if found:
            self.say(f"WSL-at-login already set up ({', '.join(found)}); left untouched")
            return
        startup.mkdir(parents=True, exist_ok=True)
        self._need(self._ps(PS_MAKE_LNK, env), "creating the Startup shortcut")
        self.say(f"wrote {lnk}")
        running = self._running(env)
        if running not in (None, "", "0"):
            self.say("WSL is already being kept running")
        else:
            self._need(self._ps(PS_START, env), "starting it now")
            self.say("started it now (hidden)")

    # -- remove
    def remove(self, include_wsl_startup: bool = False) -> None:
        distro = check_distro(self.distro())
        r = self._systemctl("disable", "--now", UNIT_NAME)
        if r.returncode != 0:
            self.say(f"note: systemctl disable: {(r.stderr or r.stdout).strip()[:200]}")
        else:
            self.say(f"{UNIT_NAME} disabled and stopped")
        if self.unit_path.is_file():
            self.unit_path.unlink()
            self.say(f"deleted {self.unit_path}")
        else:
            self.say(f"no unit file at {self.unit_path}")
        self._systemctl("daemon-reload")
        self.say("lingering was left on (turn it off with `loginctl disable-linger "
                 f"{self.user}` if nothing else needs it)")
        startup = self.startup_folder()
        lnk = startup / LNK_NAME
        if not include_wsl_startup:
            self.say("the WSL-at-login shortcut was left in place (other WSL services may use "
                     f"it); to remove it by hand, delete {lnk} or run "
                     "`remove --include-wsl-startup`")
            return
        # Stop the running keep-alive first, then delete the shortcut we create (by its path).
        r = self._ps(PS_STOP, self._ps_env(distro, startup))
        self.say("stopped the running keep-alive" if r.returncode == 0
                 else f"note: could not stop the keep-alive: {r.stderr.strip()[:200]}")
        if lnk.is_file():
            lnk.unlink()
            self.say(f"deleted {lnk}")
        else:
            self.say(f"not present: {lnk}")

    # -- status
    def status(self, port: int) -> bool:
        """Print one line per check, the two parts separately; True when all is in place."""
        distro = check_distro(self.distro())
        startup = self.startup_folder()
        enabled = self._systemctl("is-enabled", UNIT_NAME)
        active = self._systemctl("is-active", UNIT_NAME)
        service = [
            ("unit file", self.unit_path.is_file(), str(self.unit_path)),
            ("unit enabled", enabled.stdout.strip() == "enabled", enabled.stdout.strip() or "?"),
            ("unit active", active.stdout.strip() == "active", active.stdout.strip() or "?"),
            ("linger", self.linger(), self.user),
            ("service answering", self.probe(port), f"127.0.0.1:{port}"),
        ]
        env = self._ps_env(distro, startup)
        found, n = self._lnks(env), self._running(env)
        wsl = [
            ("Startup shortcut keeping WSL running", bool(found),
             ", ".join(found) if found else f"none in {startup}" if found is not None
             else "could not check"),
            ("keep-alive running", n not in (None, "", "0"),
             f"{n} process(es)" if n is not None else "could not check"),
        ]
        for title, checks in (("video search service (systemd user unit)", service),
                              ("WSL at login (Windows side, optional)", wsl)):
            self.say(f"{title}:")
            for name, ok, detail in checks:
                self.say(f"  {'ok  ' if ok else 'FAIL'} {name}: {detail}")
        return all(ok for _, ok, _ in service + wsl)
