"""The Windows start shortcut generator (no Windows folders are touched)."""

from pathlib import Path

import pytest

from videosearch import cli, shortcut
from videosearch.shortcut import ShortcutError, generate, render_bat

PROJECT = Path("/home/u/my projects/video search")


def test_render_contains_values_quoted():
    text = render_bat("Ubuntu 24", PROJECT.as_posix(), "/home/u/my cfg/config.toml", 8713)
    assert 'set "PORT=8713"' in text
    assert ('start "Video search service" /min wsl.exe -d "Ubuntu 24" '
            '--cd "/home/u/my projects/video search" -- '
            '"/home/u/my projects/video search/.venv/bin/videosearch" '
            '--config "/home/u/my cfg/config.toml" serve --port 8713') in text
    assert "curl.exe" in text and 'start "" "http://localhost:%PORT%/"' in text


def test_render_escapes_percent_and_rejects_quotes():
    assert "50%%" in render_bat("d", "/p/50%", "/c.toml", 8700)
    with pytest.raises(ShortcutError):
        render_bat("d", '/p/"x', "/c.toml", 8700)
    with pytest.raises(ShortcutError):
        render_bat("d", "/p", "/c.toml", 0)


def kw(tmp_path, **over):
    base = dict(distro="D", project=PROJECT, config=tmp_path / "config.toml", port=8700,
                data_dir=tmp_path / "data", environ={})
    return {**base, **over}


def test_writes_crlf_into_data_folder_by_default(tmp_path):
    (p,) = generate(**kw(tmp_path))
    assert p == tmp_path / "data" / shortcut.BAT_NAME
    raw = p.read_bytes()
    assert b"\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b"")


def test_out_dir(tmp_path):
    (p,) = generate(**kw(tmp_path, out=tmp_path / "elsewhere"))
    assert p.parent == tmp_path / "elsewhere" and p.exists()


def test_refuses_without_wsl_unless_distro_given(tmp_path):
    with pytest.raises(ShortcutError, match="WSL"):
        generate(**kw(tmp_path, distro=None))
    assert not (tmp_path / "data").exists()
    (p,) = generate(**kw(tmp_path, distro=None, environ={"WSL_DISTRO_NAME": "FromEnv"}))
    assert '-d "FromEnv"' in p.read_text()


def test_start_menu_and_desktop_use_resolver(tmp_path):
    asked = []

    def resolver(kind):
        asked.append(kind)
        return tmp_path / kind

    paths = generate(**kw(tmp_path, start_menu=True, desktop=True, resolver=resolver))
    assert asked == ["Programs", "Desktop"]
    assert paths == [tmp_path / "Programs" / shortcut.MENU_NAME,
                     tmp_path / "Desktop" / shortcut.MENU_NAME]
    assert all(p.exists() for p in paths)
    assert not (tmp_path / "data").exists()   # default location only when nothing else asked


def test_cli_command(config_file, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("WSL_DISTRO_NAME", "TestDistro")
    out = tmp_path / "o"
    assert cli.main(["-c", str(config_file), "shortcut", "--out", str(out),
                     "--project", str(tmp_path)]) == 0
    text = (out / shortcut.BAT_NAME).read_text()
    assert f'--config "{config_file.resolve().as_posix()}"' in text
    assert f"wrote {out / shortcut.BAT_NAME}" in capsys.readouterr().out
    monkeypatch.delenv("WSL_DISTRO_NAME")
    assert cli.main(["-c", str(config_file), "shortcut", "--out", str(out)]) == 2
