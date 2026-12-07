"""Autostart: unit file, keep-alive .cmd, PowerShell commands and the install/remove/status flows.

Nothing real is touched: runners are fakes, folders are temp dirs.
"""

from pathlib import Path

import pytest

from videosearch import autostart, cli
from videosearch.autostart import Autostart, AutostartError, Result, render_unit


class Fake:
    """Records every command; answers like systemctl / loginctl / PowerShell would."""

    def __init__(self, linger="no", enable_linger_rc=0, active="active", enabled="enabled",
                 running="0", lnks=""):
        self.calls: list[tuple[list[str], dict | None]] = []
        self.linger, self.enable_linger_rc = linger, enable_linger_rc
        self.active, self.enabled, self.running, self.lnks = active, enabled, running, lnks

    def __call__(self, argv, env=None):
        self.calls.append((argv, env))
        if argv[0] == "powershell.exe":
            script = argv[-1]
            if script == autostart.PS_RUNNING:
                return Result(0, self.running + "\r\n")
            if script == autostart.PS_FIND_LNK:
                return Result(0, self.lnks)
            return Result(0)
        if argv[0] == "loginctl" and argv[1] == "show-user":
            return Result(0, self.linger + "\n")
        if argv[0] == "loginctl":
            return Result(self.enable_linger_rc, "", "Access denied" if self.enable_linger_rc else "")
        if argv[2] == "is-enabled":
            return Result(0, self.enabled + "\n")
        if argv[2] == "is-active":
            return Result(0, self.active + "\n")
        return Result(0)

    def cmds(self):
        return [" ".join(a) for a, _ in self.calls if a[0] != "powershell.exe"]

    def scripts(self):
        return [(a[-1], e) for a, e in self.calls if a[0] == "powershell.exe"]


@pytest.fixture
def env(tmp_path):
    project = tmp_path / "proj dir"
    (project / ".venv" / "bin").mkdir(parents=True)
    (project / ".venv" / "bin" / "videosearch").write_text("")
    cfg = tmp_path / "cfg" / "config.toml"
    cfg.parent.mkdir()
    cfg.write_text("")
    startup = tmp_path / "win" / "Startup"
    out: list[str] = []
    fake = Fake()

    def make(**kw):
        opts = dict(runner=fake, resolver=lambda k: {"Startup": startup}[k],
                    to_win=lambda p: "C:" + p.replace("/", "\\"),
                    environ={"WSL_DISTRO_NAME": "Distro 1"}, unit_dir=tmp_path / "units",
                    project=project, user="me", probe=lambda port: True, say=out.append)
        opts.update(kw)
        return Autostart(**opts)

    return type("E", (), dict(make=staticmethod(make), fake=fake, out=out, cfg=cfg,
                              startup=startup, tmp=tmp_path, project=project))


def test_unit_text():
    t = render_unit("/p/my proj", "/c/config.toml")
    assert 'WorkingDirectory="/p/my proj"' in t
    assert 'ExecStart="/p/my proj/.venv/bin/videosearch" --config /c/config.toml serve' in t
    assert "Restart=on-failure\nRestartSec=5\n" in t
    assert t.rstrip().endswith("[Install]\nWantedBy=default.target")
    assert "50%%" in render_unit("/p", "/c/50%/config.toml")
    with pytest.raises(AutostartError):
        render_unit("/p", "relative.toml")


def test_powershell_scripts_are_constant_and_hidden():
    assert "CreateShortcut($env:VS_LNK)" in autostart.PS_MAKE_LNK
    assert "conhost.exe" in autostart.PS_MAKE_LNK
    for script in (autostart.PS_MAKE_LNK, autostart.PS_START):
        assert "--headless wsl.exe -d" in script and "--exec sleep infinity" in script
        assert '$env:VS_DISTRO' in script
    assert "-WindowStyle Hidden" in autostart.PS_START and "Start-Process" in autostart.PS_START
    assert "$env:VS_STARTUP" in autostart.PS_FIND_LNK
    with pytest.raises(AutostartError):
        autostart.check_distro('bad"name')


def test_install_default_is_linux_side_only(env):
    env.make().install(env.cfg, 8700)
    unit = (env.tmp / "units" / autostart.UNIT_NAME).read_text()
    exe = (env.project / ".venv/bin/videosearch").as_posix()
    assert f'ExecStart="{exe}" --config {env.cfg.as_posix()} serve' in unit
    assert env.fake.cmds() == [
        "systemctl --user daemon-reload", "systemctl --user enable --now videosearch.service",
        "loginctl show-user me -p Linger --value", "loginctl enable-linger me"]
    assert env.fake.scripts() == [] and not env.startup.exists()
    assert any("--wsl-at-login" in line for line in env.out)


def test_install_wsl_at_login_creates_shortcut_and_starts_it(env):
    env.make().install(env.cfg, 8700, wsl_at_login=True)
    scripts = env.fake.scripts()
    assert [s for s, _ in scripts] == [autostart.PS_FIND_LNK, autostart.PS_MAKE_LNK,
                                       autostart.PS_RUNNING, autostart.PS_START]
    e = scripts[1][1]
    assert e["VS_LNK"] == "C:" + (env.startup / autostart.LNK_NAME).as_posix().replace("/", "\\")
    assert e["VS_DISTRO"] == "Distro 1" and e["VS_STARTUP"].startswith("C:")
    assert e["WSLENV"].split(":") == ["VS_STARTUP", "VS_DISTRO", "VS_LNK"]
    assert env.startup.is_dir()


def test_install_wsl_at_login_leaves_existing_shortcut(env):
    env.fake.lnks = "My own WSL.lnk\r\n"
    env.make().install(env.cfg, 8700, wsl_at_login=True)
    assert [s for s, _ in env.fake.scripts()] == [autostart.PS_FIND_LNK]
    assert any("left untouched" in line and "My own WSL.lnk" in line for line in env.out)


def test_install_wsl_at_login_skips_start_when_running(env):
    env.fake.running = "2"
    env.make().install(env.cfg, 8700, wsl_at_login=True)
    assert autostart.PS_START not in [s for s, _ in env.fake.scripts()]


def test_install_config_made_absolute(env, monkeypatch):
    monkeypatch.chdir(env.cfg.parent)
    env.make().install(Path("config.toml"), 8700)
    unit = (env.tmp / "units" / autostart.UNIT_NAME).read_text()
    assert f"--config {env.cfg.resolve().as_posix()} serve" in unit


def test_install_skips_linger_when_on(env):
    env.fake.linger = "yes"
    env.make().install(env.cfg, 8700)
    assert "loginctl enable-linger me" not in env.fake.cmds()


def test_install_stops_when_linger_needs_root(env):
    env.fake.enable_linger_rc = 1
    with pytest.raises(AutostartError, match="enable-linger me"):
        env.make().install(env.cfg, 8700, wsl_at_login=True)
    assert env.fake.scripts() == []                     # Windows side not reached
    assert not any("sudo" in c for c in env.fake.cmds())


def test_install_refuses_outside_wsl(env):
    with pytest.raises(AutostartError, match="WSL_DISTRO_NAME"):
        env.make(environ={}).install(env.cfg, 8700)
    assert env.fake.calls == [] and not (env.tmp / "units").exists()


def test_install_errors_before_changing_anything(env):
    with pytest.raises(AutostartError, match="no config"):
        env.make().install(None, 8700)
    (env.project / ".venv/bin/videosearch").unlink()
    with pytest.raises(AutostartError, match="not found"):
        env.make().install(env.cfg, 8700)
    assert env.fake.calls == []


def test_remove_keeps_shortcut_by_default(env):
    a = env.make()
    a.install(env.cfg, 8700)
    env.startup.mkdir(parents=True)
    (env.startup / autostart.LNK_NAME).write_text("")
    env.fake.calls.clear()
    env.out.clear()
    a.remove()
    assert not (env.tmp / "units" / autostart.UNIT_NAME).exists()
    assert (env.startup / autostart.LNK_NAME).exists()
    assert env.fake.cmds() == ["systemctl --user disable --now videosearch.service",
                               "systemctl --user daemon-reload"]
    assert env.fake.scripts() == []
    text = "\n".join(env.out)
    assert "lingering was left on" in text and "left in place" in text
    assert str(env.startup / autostart.LNK_NAME) in text


def test_remove_include_wsl_startup(env):
    a = env.make()
    env.startup.mkdir(parents=True)
    (env.startup / autostart.LNK_NAME).write_text("")
    a.remove(include_wsl_startup=True)
    assert not (env.startup / autostart.LNK_NAME).exists()
    assert [s for s, _ in env.fake.scripts()] == [autostart.PS_STOP]


def test_remove_when_nothing_installed(env):
    env.make().remove(include_wsl_startup=True)
    assert any("not present" in line for line in env.out)
    assert any("no unit file" in line for line in env.out)


def test_status_two_parts(env):
    a = env.make()
    a.install(env.cfg, 8700)
    env.fake.linger, env.fake.running, env.fake.lnks = "yes", "2", "Start WSL.lnk\n"
    env.out.clear()
    assert a.status(8700) is True
    assert sum(line.startswith("  ok") for line in env.out) == 7
    assert env.out[0].startswith("video search service") and "WSL at login" in env.out[6]
    env.fake.active, env.fake.running, env.fake.lnks = "inactive", "0", ""
    env.out.clear()
    assert env.make(probe=lambda p: False).status(8700) is False
    failed = [line.strip().split(":")[0] for line in env.out if "FAIL" in line]
    assert failed == ["FAIL unit active", "FAIL service answering",
                      "FAIL Startup shortcut keeping WSL running", "FAIL keep-alive running"]


def test_status_refuses_outside_wsl(env):
    with pytest.raises(AutostartError):
        env.make(environ={}).status(8700)


def test_cli_wiring(env, monkeypatch, config_file):
    seen = {}

    class Spy(Autostart):
        def install(self, config, port, wsl_at_login=False):
            seen["install"] = (config, port, wsl_at_login)

        def remove(self, include_wsl_startup=False):
            seen["remove"] = include_wsl_startup

        def status(self, port):
            seen["status"] = port
            return False

    monkeypatch.setattr(autostart, "Autostart", Spy)
    assert cli.main(["autostart", "install", "--config", str(config_file)]) == 0
    assert seen["install"][0].samefile(config_file) and seen["install"][1:] == (8700, False)
    assert cli.main(["autostart", "install", "--wsl-at-login", "-c", str(config_file)]) == 0
    assert seen["install"][2] is True
    assert cli.main(["autostart", "remove"]) == 0 and seen["remove"] is False
    assert cli.main(["autostart", "remove", "--include-wsl-startup"]) == 0 and seen["remove"]
    assert cli.main(["-c", str(config_file), "autostart", "status"]) == 1 and seen["status"] == 8700
