"""The local service: API, jobs, media, open actions and request guards (no GPU, no real launches)."""

import dataclasses
import os
import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from test_ingest import drop, make_video, media  # noqa: F401  (fixtures)
from test_search import add_clip, add_video
from videosearch import cli, db
from videosearch.config import Ingest as IngestCfg
from videosearch.config import Players, Search as SearchCfg, ensure_folders, load_config
from videosearch.joblock import JobBusy, JobLock
from videosearch.search import Searcher
from videosearch.service import create_app
from videosearch.winopen import SCRIPT_EXPLORER, Launcher, LaunchError, display_path, to_windows_path

BASE = "http://localhost:8700"


@pytest.fixture
def cfg(config_file):
    c = load_config(config_file)
    ensure_folders(c)
    return c


class Spy:
    """Records launch commands instead of running them; converts paths like wslpath would."""

    def __init__(self):
        self.commands = []

    def run(self, cmd):
        self.commands.append(cmd)

    def launcher(self):
        return Launcher(runner=self.run, converter=lambda p: "C:" + p.replace("/", "\\"))


def make_client(cfg, spy=None, **kw):
    spy = spy or Spy()
    app = create_app(cfg, launcher=spy.launcher(), **kw)
    return TestClient(app, base_url=BASE), spy


@pytest.fixture
def lib(cfg):
    """A library with one original (a.mp4, two clips), one copy (a_copy.mp4) and one other video."""
    folder = cfg.folders.library
    for name, data in (("a.mp4", bytes(range(256)) * 4), ("a_copy.mp4", b"x"), ("b.mkv", b"y" * 10)):
        (folder / name).write_bytes(data)
    con = db.connect(cfg.folders.db_path)
    a = add_video(con, "a.mp4", speech="en", text="ja", path=str(folder / "a.mp4"))
    c0 = add_clip(con, a, 0, transcript="the quick brown fox", start=0.0, end=4.0)
    c1 = add_clip(con, a, 1, transcript="jumps over the lazy dog", start=4.0, end=9.0)
    copy = add_video(con, "a_copy.mp4", status="duplicate", duplicate_of=a,
                     path=str(folder / "a_copy.mp4"))
    b = add_video(con, "b.mkv", speech="de", path=str(folder / "b.mkv"))
    c2 = add_clip(con, b, 0, transcript="guten tag zusammen")
    thumb = cfg.folders.sidecars / "sha-a.mp4" / "thumbs" / "0.jpg"
    thumb.parent.mkdir(parents=True)
    thumb.write_bytes(b"\xff\xd8jpegdata")
    con.commit()
    con.close()
    return SimpleNamespace(a=a, copy=copy, b=b, c0=c0, c1=c1, c2=c2, folder=folder)


# ------------------------------------------------------------------ search API

def test_search_json_shape_and_thumbnail_url(cfg, lib):
    client, _ = make_client(cfg)
    r = client.get("/api/search", params={"q": '"quick brown fox"', "n": 5})   # a phrase: keyword hit
    assert r.status_code == 200
    body = r.json()
    assert body["query"] == '"quick brown fox"' and body["device"] == "cuda"
    assert set(body["timings_ms"]) >= {"vector", "keyword", "total"}
    assert body["rrf_k"] == 60
    assert set(body["weights"]) >= {"vector", "keyword", "subject", "tag", "confirmed", "action"}
    top = body["results"][0]
    assert top["video_id"] == lib.a and top["clip_id"] == lib.c0
    assert top["thumbnail"].startswith(f"/api/thumb/{lib.c0}?v=")          # a URL, never a filesystem path
    assert top["video_url"] == f"/api/video/{lib.a}?v={top['sha256'][:16]}"
    assert "«quick brown fox»" in top["snippet"] or "«quick»" in top["snippet"]
    assert top["has_duplicates"] and top["duplicates"][0]["file_name"] == "a_copy.mp4"
    assert top["windows_path"] == display_path(top["path"])          # shown on the page
    assert top["duplicates"][0]["windows_path"] == display_path(top["duplicates"][0]["path"])
    assert str(cfg.folders.sidecars) not in r.text
    assert top["more_total"] == 0                               # the other clip is a weak match
    assert top["similarity"] is not None and body["all"] is False
    weak = client.get("/api/search", params={"q": '"quick brown fox"', "all": 1}).json()
    assert weak["all"] is True and weak["results"][0]["more_total"] == 1
    # without quotes the search is meaning-only: no keyword rank, and a snippet all the same
    plain = client.get("/api/search", params={"q": "quick brown fox", "all": 1}).json()["results"][0]
    assert plain["ranks"]["keyword"] is None and plain["snippet_is_match"] is False
    assert plain["clip_id"] == lib.c0 and plain["snippet"] == "the quick brown fox"


def test_search_and_file_cards_carry_the_sound_notes(cfg, lib):
    side = cfg.folders.sidecars / "sha-a.mp4"
    (side / "audio.json").write_text(
        '{"clips": {"0": {"notes": "excited speech in English; loud"}, "1": {"notes": "music"}}}')
    client, _ = make_client(cfg)
    top = client.get("/api/search", params={"q": "quick brown fox", "all": 1}).json()["results"][0]
    assert top["clip_id"] == lib.c0 and top["sound_notes"] == "excited speech in English; loud"
    other = {r["video_id"]: r for r in client.get(
        "/api/search", params={"q": "guten tag", "all": 1}).json()["results"]}
    assert other[lib.b]["sound_notes"] == ""                   # no audio.json: empty
    group = client.get("/api/duplicates").json()["groups"][0]
    assert group["original"]["sound_notes"] == "excited speech in English; loud"   # first clip


def test_search_returns_the_english_translation_of_the_clip(cfg, lib):
    con = db.connect(cfg.folders.db_path)
    con.execute("UPDATE clips SET translation='good day everyone' WHERE id=?", (lib.c2,))
    con.close()
    client, _ = make_client(cfg)
    hits = {r["clip_id"]: r for r in client.get(
        "/api/search", params={"q": "guten tag", "all": 1}).json()["results"]}
    assert hits[lib.c2]["translation"] == "good day everyone"
    plain = client.get("/api/search", params={"q": "quick brown fox", "all": 1}).json()["results"][0]
    assert plain["clip_id"] == lib.c0 and plain["translation"] is None


def test_search_cutoff_empty_shape_and_all_param(cfg, lib):
    client, _ = make_client(cfg)
    body = client.get("/api/search", params={"q": "nothing like this"}).json()
    assert body["results"] == [] and body["all"] is False and body["hidden"] == 3
    assert set(body) >= {"query", "lang", "device", "timings_ms", "all", "hidden", "results"}
    body = client.get("/api/search", params={"q": "nothing like this", "all": 1}).json()
    assert body["all"] is True and body["hidden"] == 0 and len(body["results"]) == 2


def test_search_language_filter_empty_query_and_limits(cfg, lib):
    client, _ = make_client(cfg)
    de = client.get("/api/search", params={"q": "tag", "lang": "de"}).json()["results"]
    assert [x["video_id"] for x in de] == [lib.b]
    assert client.get("/api/search", params={"q": "  "}).json()["results"] == []
    assert client.get("/api/search", params={"q": "x", "n": 0}).status_code == 422
    assert client.get("/api/search", params={"q": "x", "n": 1000}).status_code == 422


def test_languages_and_duplicates(cfg, lib):
    client, _ = make_client(cfg)
    langs = {e["lang"]: e for e in client.get("/api/languages").json()["languages"]}
    assert langs["en"] == {"lang": "en", "speech": 1, "text": 0, "videos": 1}
    assert langs["ja"]["text"] == 1 and langs["de"]["videos"] == 1
    groups = client.get("/api/duplicates").json()["groups"]
    assert len(groups) == 1
    g = groups[0]
    assert g["original"]["video_id"] == lib.a and g["original"]["file_name"] == "a.mp4"
    assert g["original"]["path"].endswith("a.mp4")
    assert [(c["video_id"], c["file_name"]) for c in g["copies"]] == [(lib.copy, "a_copy.mp4")]


def test_browse_lists_library_videos_by_group_folder(cfg, lib):
    folder = cfg.folders.library
    con = db.connect(cfg.folders.db_path)
    (folder / "Zebra").mkdir()
    (folder / "alpha").mkdir()
    z = add_video(con, "z.mp4", path=str(folder / "Zebra" / "z.mp4"))
    x2 = add_video(con, "B2.mp4", path=str(folder / "alpha" / "B2.mp4"))
    x1 = add_video(con, "a1.mp4", path=str(folder / "alpha" / "a1.mp4"))
    for i in range(3):
        add_clip(con, x1, i)
    add_video(con, "gone.mp4", path=str(folder / "alpha" / "gone.mp4"))
    con.execute("UPDATE videos SET missing=1 WHERE orig_name='gone.mp4'")
    add_video(con, "busy.mp4", status="failed", path=str(folder / "alpha" / "busy.mp4"))
    add_video(con, "out.mp4", path="/elsewhere/out.mp4")
    con.commit()
    con.close()
    client, _ = make_client(cfg)
    d = client.get("/api/browse").json()
    assert [(g["folder"], [v["video_id"] for v in g["videos"]]) for g in d["groups"]] == [
        ("alpha", [x1, x2]), ("Zebra", [z]), ("", [lib.a, lib.b])]   # copies and missing left out
    assert d["count"] == 5
    a1 = d["groups"][0]["videos"][0]
    con = db.connect(cfg.folders.db_path)
    mid = [r[0] for r in con.execute("SELECT id FROM clips WHERE video_id=? ORDER BY idx", (x1,))][1]
    con.close()
    assert a1["file_name"] == "a1.mp4" and a1["thumbnail"].startswith(f"/api/thumb/{mid}?v=")
    assert a1["video_url"].startswith(f"/api/video/{x1}?v=")
    assert d["groups"][1]["videos"][0]["thumbnail"] is None


# ------------------------------------------------------------------ media

def test_thumbnail(cfg, lib):
    client, _ = make_client(cfg)
    r = client.get(f"/api/thumb/{lib.c0}")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert r.content == b"\xff\xd8jpegdata"
    assert client.get(f"/api/thumb/{lib.c1}").status_code == 404     # file missing
    assert client.get("/api/thumb/99999").status_code == 404


def test_video_range_streaming(cfg, lib):
    client, _ = make_client(cfg)
    data = bytes(range(256)) * 4
    full = client.get(f"/api/video/{lib.a}")
    assert full.status_code == 200 and full.headers["content-type"] == "video/mp4"
    assert full.headers["accept-ranges"] == "bytes" and full.content == data
    assert full.headers["cache-control"] == "private, no-cache"   # revalidate: ids can be reused

    part = client.get(f"/api/video/{lib.a}", headers={"Range": "bytes=10-19"})
    assert part.status_code == 206
    assert part.headers["content-range"] == f"bytes 10-19/{len(data)}"
    assert part.content == data[10:20]

    tail = client.get(f"/api/video/{lib.a}", headers={"Range": "bytes=1000-"})
    assert tail.status_code == 206 and tail.content == data[1000:]
    suffix = client.get(f"/api/video/{lib.a}", headers={"Range": "bytes=-5"})
    assert suffix.status_code == 206 and suffix.content == data[-5:]
    bad = client.get(f"/api/video/{lib.a}", headers={"Range": "bytes=5000-6000"})
    assert bad.status_code == 416
    assert client.head(f"/api/video/{lib.a}").status_code == 200
    mkv = client.get(f"/api/video/{lib.b}")
    assert mkv.headers["content-type"] == "video/x-matroska"


def test_video_serves_the_preview_copy_when_there_is_one(cfg, lib):
    client, _ = make_client(cfg)
    copy = cfg.folders.sidecars / "sha-a.mp4" / "preview.mp4"
    copy.parent.mkdir(parents=True, exist_ok=True)
    copy.write_bytes(b"fixed-size copy")
    r = client.get(f"/api/video/{lib.a}")
    assert r.status_code == 200 and r.content == b"fixed-size copy"
    assert r.headers["content-type"] == "video/mp4"
    assert r.headers["cache-control"] == "private, no-cache"
    copy.unlink()
    assert client.get(f"/api/video/{lib.a}").content == bytes(range(256)) * 4
    (lib.folder / "a.mp4").unlink()          # the original is gone: no copy served either
    copy.write_bytes(b"fixed-size copy")
    assert client.get(f"/api/video/{lib.a}").status_code == 404


def test_video_missing_file_and_unknown_id(cfg, lib):
    client, _ = make_client(cfg)
    (lib.folder / "b.mkv").unlink()
    assert client.get(f"/api/video/{lib.b}").status_code == 404
    assert client.get("/api/video/99999").status_code == 404


WEB = Path(__file__).resolve().parent.parent / "src" / "videosearch" / "web"


def test_web_page_and_assets_are_served(cfg):
    client, _ = make_client(cfg)
    types = {"/": "text/html", "/index.html": "text/html", "/app.js": "javascript",
             "/util.js": "javascript", "/style.css": "text/css",
             "/manifest.webmanifest": "manifest+json", "/icon.svg": "image/svg+xml"}
    for url, kind in types.items():
        r = client.get(url)
        assert r.status_code == 200, url
        assert kind in r.headers["content-type"], (url, r.headers["content-type"])
        assert r.headers["cache-control"] == "no-cache", url  # updates show without a hard reload
    assert "<title>Video search</title>" in client.get("/").text
    assert client.get("/api/nope").status_code == 404
    assert client.get("/nope.js").status_code == 404


def test_manifest_is_valid_json_with_local_icons(cfg):
    client, _ = make_client(cfg)
    m = client.get("/manifest.webmanifest").json()
    assert m["name"] and m["start_url"] == "/" and m["display"] == "standalone"
    assert m["icons"]
    for icon in m["icons"]:
        assert client.get(icon["src"]).status_code == 200


def test_html_references_only_local_assets(cfg):
    import re
    html = (WEB / "index.html").read_text(encoding="utf-8")
    refs = re.findall(r'(?:src|href|action)="([^"]*)"', html)
    assert refs
    client, _ = make_client(cfg)
    for ref in refs:
        assert ref.startswith("/") and not ref.startswith("//"), ref   # same-origin paths only
        assert client.get(ref).status_code == 200, ref
    assert not re.search(r"https?://", html)
    for name in ("app.js", "util.js", "style.css"):
        assert not re.search(r"https?://(?!localhost)", (WEB / name).read_text(encoding="utf-8")), name
    # untrusted text must never reach innerHTML
    assert "innerHTML" not in (WEB / "app.js").read_text(encoding="utf-8").replace("never innerHTML", "")


def test_page_has_no_skip_captions_and_has_the_upgrade_button():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    js = (WEB / "app.js").read_text(encoding="utf-8")
    assert "kip captions" not in html and "opt-skip" not in html + js and "skip_captions" not in js
    assert 'id="btn-upgrade"' in html and "/api/upgrade" in js
    assert "Upgrade library (" in js and "out of date" in js


def test_page_shows_the_translation_as_text_only():
    js = (WEB / "app.js").read_text(encoding="utf-8")
    line = next(l for l in js.splitlines() if "r.translation" in l)
    assert '"English: " + r.translation' in line and "innerHTML" not in line


def test_web_assets_are_in_the_package():
    for name in ("index.html", "app.js", "util.js", "style.css", "manifest.webmanifest", "icon.svg"):
        assert (WEB / name).is_file(), name


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_js_syntax_and_helpers():
    import subprocess
    for name in ("app.js", "util.js"):
        subprocess.run(["node", "--check", str(WEB / name)], check=True)
    subprocess.run(["node", str(Path(__file__).parent / "web_util_check.js")], check=True)


# ------------------------------------------------------------------ open actions

def test_open_default_player_command(cfg, lib, monkeypatch):
    monkeypatch.setenv("WSLENV", "FOO/p")
    client, spy = make_client(cfg)
    assert client.post(f"/api/open/{lib.a}").json() == {"ok": True}
    (cmd,) = spy.commands
    assert cmd.argv[:4] == ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command"]
    assert "explorer.exe" in cmd.argv[4] and "/select" not in cmd.argv[4]
    assert cmd.env["VS_PATH"] == "C:" + str(lib.folder / "a.mp4").replace("/", "\\")
    assert cmd.env["WSLENV"] == "FOO/p:VS_PATH"      # existing entries kept, ours added
    assert str(lib.folder) not in cmd.argv[4]        # the path never appears in the script


def test_explorer_command(cfg, lib):
    client, spy = make_client(cfg)
    assert client.post(f"/api/explorer/{lib.a}").status_code == 200
    (cmd,) = spy.commands
    script = cmd.argv[4]
    assert script == SCRIPT_EXPLORER
    # reuses a window on the folder, selects the file itself and raises the window
    assert "/select," in script and "SelectItem($item, 29)" in script
    assert "SetForegroundWindow" in script and "$env:VS_PATH" in script
    assert str(lib.folder) not in script                 # the path never appears in the script
    assert set(cmd.env) == {"VS_PATH", "WSLENV"}


def test_open_at_uses_vlc_with_start_time(cfg, lib, tmp_path):
    vlc = tmp_path / "vlc.exe"
    vlc.write_bytes(b"")
    cfg2 = dataclasses.replace(cfg, players=Players(vlc=str(vlc)))
    client, spy = make_client(cfg2)
    assert client.post(f"/api/open_at/{lib.c1}", params={"t": 7.5}).status_code == 200
    assert client.post(f"/api/open_at/{lib.c1}").status_code == 200   # default: the clip's start
    first, second = spy.commands
    assert "--start-time=" in first.argv[4] and "$env:VS_EXE" in first.argv[4]
    assert first.env["VS_START"] == "7.5" and second.env["VS_START"] == "4"
    assert first.env["VS_EXE"].endswith("vlc.exe") and first.env["VS_PATH"].endswith("a.mp4")
    assert set(first.env["WSLENV"].split(":")) >= {"VS_PATH", "VS_EXE", "VS_START"}


def test_open_at_rejects_bad_input_and_missing_vlc(cfg, lib, tmp_path):
    client, spy = make_client(cfg)                       # no VLC configured
    assert client.post(f"/api/open_at/{lib.c0}").status_code == 400
    vlc = tmp_path / "vlc.exe"
    vlc.write_bytes(b"")
    client, spy = make_client(dataclasses.replace(cfg, players=Players(vlc=str(vlc))))
    for bad in ("-1", "nan", "inf", "abc", "1e12"):
        assert client.post(f"/api/open_at/{lib.c0}", params={"t": bad}).status_code == 422
    assert client.post("/api/open_at/99999").status_code == 404
    gone = dataclasses.replace(cfg, players=Players(vlc=str(tmp_path / "missing.exe")))
    client, _ = make_client(gone)
    assert client.post(f"/api/open_at/{lib.c0}").status_code == 400
    assert spy.commands == []


def test_open_actions_404_when_file_gone_and_ids_only(cfg, lib):
    client, spy = make_client(cfg)
    (lib.folder / "a.mp4").unlink()
    for url in (f"/api/open/{lib.a}", f"/api/explorer/{lib.a}"):
        assert client.post(url).status_code == 404
    assert client.post("/api/open/99999").status_code == 404
    # Paths and commands are not accepted anywhere: ids in the URL only, extra input is ignored.
    assert client.post("/api/open/%2Fetc%2Fpasswd").status_code in (404, 405, 422)
    assert client.post("/api/open/abc").status_code == 422
    client.post(f"/api/open/{lib.b}", params={"path": "/etc/passwd"}, json={"path": "/etc/passwd"})
    assert all("passwd" not in str(c) for c in spy.commands)
    assert spy.commands and spy.commands[0].env["VS_PATH"].endswith("b.mkv")


def test_launch_failure_is_a_502(cfg, lib):
    def boom(cmd):
        raise LaunchError("powershell.exe not found")

    app = create_app(cfg, launcher=Launcher(runner=boom, converter=lambda p: p))
    client = TestClient(app, base_url=BASE)
    r = client.post(f"/api/open/{lib.a}")
    assert r.status_code == 502 and "powershell" in r.json()["detail"]


def test_path_endpoint_for_copying(cfg, lib):
    client, _ = make_client(cfg)
    d = client.get(f"/api/path/{lib.a}").json()
    assert d["path"].endswith("a.mp4") and d["windows_path"].startswith("C:") and d["exists"]
    assert client.get("/api/path/99999").status_code == 404


@pytest.mark.skipif(shutil.which("wslpath") is None, reason="needs wslpath")
def test_wslpath_conversion_of_a_temp_file(tmp_path):
    f = tmp_path / "odd ‘name’ 🎬.mp4"
    f.write_bytes(b"")
    win = to_windows_path(str(f))
    assert win.endswith("odd ‘name’ 🎬.mp4") and "\\" in win and "/" not in win


# ------------------------------------------------------------------ security

def test_host_header_must_be_our_own_loopback_name_and_port(cfg, lib):
    app = create_app(cfg)
    for host, ok in (("localhost:8700", True), ("127.0.0.1:8700", True), ("[::1]:8700", True),
                     ("evil.example:8700", False), ("localhost:9999", False), ("localhost", False),
                     ("127.0.0.1.evil.example:8700", False), ("", False)):
        client = TestClient(app, base_url="http://localhost:8700")
        r = client.get("/api/status", headers={"host": host})
        assert (r.status_code == 200) == ok, host
        if not ok:
            assert r.status_code == 403


def test_post_with_foreign_origin_is_refused(cfg, lib):
    client, spy = make_client(cfg)
    for origin in ("http://evil.example", "http://localhost:9999", "null", "https://localhost:8700"):
        r = client.post(f"/api/open/{lib.a}", headers={"origin": origin})
        assert r.status_code == 403, origin
    assert spy.commands == []
    assert client.post(f"/api/open/{lib.a}", headers={"origin": BASE}).status_code == 200
    assert client.post(f"/api/open/{lib.a}", headers={"origin": "http://127.0.0.1:8700"}).status_code == 200
    assert client.post(f"/api/open/{lib.a}").status_code == 200       # no Origin: not a browser
    # Foreign origins can still not start jobs either.
    assert client.post("/api/ingest", headers={"origin": "http://evil.example"}).status_code == 403
    assert client.get("/api/status", headers={"origin": "http://evil.example"}).status_code == 200


def test_serve_refuses_non_loopback_host(config_file, capsys):
    for host in ("0.0.0.0", "192.168.1.5", "example.com", ""):
        assert cli.main(["-c", str(config_file), "serve", "--host", host or "::"]) == 2
    assert "loopback" in capsys.readouterr().err
    for host in ("127.0.0.1", "::1", "localhost", "127.0.0.2"):
        cli.check_loopback(host)


# ------------------------------------------------------------------ status

def test_status_counts_inbox_and_out_of_date(cfg, lib):
    inbox = cfg.folders.inbox
    old, fresh = inbox / "old.mp4", inbox / "fresh.mp4"
    old.write_bytes(b"1")
    fresh.write_bytes(b"2")
    t = time.time() - 3600
    os.utime(old, (t, t))
    (inbox / "_failed").mkdir(exist_ok=True)
    (inbox / "_failed" / "bad.mp4").write_bytes(b"3")
    (inbox / "notes.txt").write_text("x")
    cfg2 = dataclasses.replace(cfg, ingest=IngestCfg(stable_seconds=60))
    client, _ = make_client(cfg2, inbox_cache_seconds=0)
    s = client.get("/api/status").json()
    assert s["inbox"] == {"ready": 1, "waiting": 1, "failed": 1}
    assert s["library"]["videos"] == 2 and s["library"]["duplicates"] == 1
    assert s["library"]["clips"] == 3 and s["library"]["searchable_clips"] == 3
    # no stage records in this fixture: every stage is out of date for both videos
    assert s["out_of_date"] == {"transcribe": {"videos": 2}, "translate": {"videos": 2}, "audio": {"videos": 2}, "caption": {"videos": 2},
                                "subjects": {"videos": 2}, "actions": {"videos": 2}, "characters": {"videos": 2}, "names": {"videos": 2}, "embed": {"videos": 2, "clips": 3}, "videos": 2}
    assert "missing" not in s
    assert s["model"] == {"loaded": False, "device": "cuda"}
    assert s["job"] == {"running": False, "kind": None, "stage": None, "external": False}
    client.get("/api/search", params={"q": "fox"})
    assert client.get("/api/status").json()["model"]["loaded"] is True


# ------------------------------------------------------------------ jobs (scripted fake runner)

class FakeIngest:
    """Stands in for `Ingest`: reports progress, then waits until released or stopped."""

    release = threading.Event()
    started = threading.Event()
    seen_device = None
    calls = []
    searcher = None

    def __init__(self, cfg, con, stop, progress):
        self.stop, self.progress = stop, progress

    def _go(self, kind, limit):
        type(self).calls.append((kind, limit, self.stop.deadline))
        type(self).seen_device = type(self).searcher.device
        self.progress({"stage": "probe", "done": 0, "total": 3, "file": None})
        self.progress({"stage": "probe", "done": 1, "total": 3, "file": "b.mp4"})
        type(self).started.set()
        while not self.stop.requested and not type(self).release.wait(0.01):
            pass
        return SimpleNamespace(stopped="interrupted" if self.stop.requested else None, job_id=7,
                               counts=lambda: {"done": 1}, failures=[])

    def run(self, limit=None):
        return self._go("ingest", limit)

    def backfill(self, stage, limit=None):
        return self._go(stage, limit)

    def upgrade(self, limit=None):
        return self._go("upgrade", limit)


@pytest.fixture
def fake(cfg, lib):
    FakeIngest.release, FakeIngest.started = threading.Event(), threading.Event()
    FakeIngest.calls, FakeIngest.seen_device = [], None
    searcher = Searcher(cfg.folders.db_path, sidecars=cfg.folders.sidecars)
    FakeIngest.searcher = searcher
    client, spy = make_client(cfg, searcher=searcher, ingest_factory=FakeIngest)
    yield client, searcher
    FakeIngest.release.set()
    client.app.state.jobs.wait(10)


def finish(client):
    FakeIngest.release.set()
    assert client.app.state.jobs.wait(10)


def test_job_lifecycle_progress_and_device_switch(fake):
    client, searcher = fake
    assert client.get("/api/jobs/current").json() == {"running": False, "job": None, "paused": None}
    assert searcher.device == "cuda"
    r = client.post("/api/ingest", json={"limit": 5, "until": "23:59"})
    assert r.status_code == 200 and r.json()["started"]
    assert FakeIngest.started.wait(10)
    cur = client.get("/api/jobs/current").json()
    job = cur["job"]
    assert cur["running"] and job["kind"] == "ingest" and job["stage"] == "probe"
    assert (job["files_done"], job["files_total"], job["current_file"]) == (1, 3, "b.mp4")
    assert job["started"].endswith("Z") and job["status"] == "running"
    assert FakeIngest.calls[0][:2] == ("ingest", 5) and FakeIngest.calls[0][2] is not None
    assert "skip_captions" not in job
    assert FakeIngest.seen_device == "cpu" and searcher.device == "cpu"      # GPU left to the job
    assert client.get("/api/search", params={"q": "fox"}).json()["device"] == "cpu"
    assert client.get("/api/status").json()["job"]["running"] is True

    finish(client)
    cur = client.get("/api/jobs/current").json()
    assert not cur["running"] and cur["job"]["status"] == "done" and cur["job"]["job_id"] == 7
    assert cur["job"]["counts"] == {"done": 1}
    assert searcher.device == "cuda"                                         # back on the GPU


def test_the_query_model_is_loaded_again_after_a_job(fake, monkeypatch):
    from videosearch.service import JobManager

    monkeypatch.setattr(JobManager, "warm_after_jobs", True)
    client, searcher = fake
    client.post("/api/ingest", json={})
    assert FakeIngest.started.wait(10)
    assert not searcher.loaded
    finish(client)
    for _ in range(200):                     # loaded in the background, not by a search
        if searcher.loaded:
            break
        time.sleep(0.02)
    assert searcher.loaded and searcher.device == "cuda" and searcher.last_used is not None


def test_default_limit_comes_from_config_and_zero_means_none(fake):
    client, _ = fake
    client.post("/api/ingest")
    assert FakeIngest.started.wait(10)
    finish(client)
    assert FakeIngest.calls[-1][1] == 500
    FakeIngest.release.clear()
    FakeIngest.started.clear()
    client.post("/api/ingest", json={"limit": 0})
    assert FakeIngest.started.wait(10)
    finish(client)
    assert FakeIngest.calls[-1][1] is None


def test_second_job_gets_409_while_one_runs(fake):
    client, _ = fake
    client.post("/api/ingest", json={})
    assert FakeIngest.started.wait(10)
    for r in (client.post("/api/ingest", json={}),
              client.post("/api/backfill", json={"stage": "embed"})):
        assert r.status_code == 409
    finish(client)
    assert client.post("/api/backfill", json={"stage": "caption", "limit": 3}).status_code == 200
    finish(client)
    assert FakeIngest.calls[-1][:2] == ("caption", 3)


def test_upgrade_endpoint_runs_an_upgrade_job(fake):
    client, searcher = fake
    r = client.post("/api/upgrade", json={"limit": 4, "until": "23:59"})
    assert r.status_code == 200 and r.json()["job"]["kind"] == "upgrade"
    assert FakeIngest.started.wait(10)
    assert FakeIngest.calls[-1][:2] == ("upgrade", 4) and FakeIngest.calls[-1][2] is not None
    assert searcher.device == "cpu"                                  # GPU left to the job
    assert client.post("/api/upgrade", json={}).status_code == 409   # one job at a time
    finish(client)
    assert client.get("/api/jobs/current").json()["job"]["status"] == "done"
    assert client.post("/api/upgrade").status_code == 200            # no body: no limit
    finish(client)
    assert FakeIngest.calls[-1][:2] == ("upgrade", None)


def test_409_when_another_process_holds_the_lock(fake, cfg):
    client, searcher = fake
    other = JobLock(cfg.folders.data)
    other.acquire("ingest")
    try:
        r = client.post("/api/ingest", json={})
        assert r.status_code == 409 and "ingest" in r.json()["detail"]
        assert client.get("/api/status").json()["job"]["external"] is True
        assert searcher.device == "cuda" and FakeIngest.calls == []
    finally:
        other.release()
    assert client.get("/api/status").json()["job"]["external"] is False
    assert client.post("/api/ingest", json={}).status_code == 200
    finish(client)


def test_cli_cannot_start_while_the_service_runs_a_job(fake, cfg, config_file, capsys):
    client, _ = fake
    client.post("/api/ingest", json={})
    assert FakeIngest.started.wait(10)
    for command in ("ingest", "caption", "embed", "audio", "upgrade"):
        assert cli.main(["-c", str(config_file), command]) == 3
    assert "already running" in capsys.readouterr().err
    finish(client)


def test_cli_runs_release_the_lock(config_file):
    # With an empty library and inbox every command finishes at once.
    assert cli.main(["-c", str(config_file), "embed"]) == 0
    assert cli.main(["-c", str(config_file), "ingest"]) == 0
    cfg = load_config(config_file)
    lock = JobLock(cfg.folders.data)
    lock.acquire("test")                      # would raise JobBusy if a command had kept it
    lock.release()


def test_stop_request(fake):
    client, _ = fake
    assert client.post("/api/jobs/stop").status_code == 409          # nothing running
    client.post("/api/ingest", json={})
    assert FakeIngest.started.wait(10)
    assert client.post("/api/jobs/stop").json() == {"stopping": True}
    assert client.get("/api/jobs/current").json()["job"]["stopping"] is True
    assert client.app.state.jobs.wait(10)
    job = client.get("/api/jobs/current").json()["job"]
    assert job["status"] == "stopped"


def test_pause_with_nothing_running_unloads_the_query_model(fake):
    client, searcher = fake
    client.get("/api/search", params={"q": "fox"})
    assert searcher.loaded
    assert client.post("/api/pause").json() == {"pausing": False, "kind": None}
    assert not searcher.loaded and searcher._parked is None
    assert client.get("/api/jobs/current").json()["paused"] is None
    assert client.post("/api/resume").status_code == 409          # nothing to resume


def test_pause_stops_the_job_unloads_and_resume_starts_it_again(fake, cfg, monkeypatch):
    from videosearch.service import JobManager

    monkeypatch.setattr(JobManager, "warm_after_jobs", True)      # a pause must not warm up
    client, searcher = fake
    client.post("/api/ingest", json={"limit": 4})
    assert FakeIngest.started.wait(10)
    client.get("/api/search", params={"q": "fox"})                 # loads the model on the CPU
    assert searcher.loaded
    assert client.post("/api/pause").json() == {"pausing": True, "kind": "ingest"}
    assert not searcher.loaded
    assert client.app.state.jobs.wait(10)
    cur = client.get("/api/jobs/current").json()
    assert cur["job"]["status"] == "paused"
    paused = cur["paused"]
    assert (paused["kind"], paused["limit"], paused["stage"]) == ("ingest", 4, "probe")
    assert (paused["files_done"], paused["files_total"]) == (1, 3)
    assert (cfg.folders.data / "paused.json").is_file()
    time.sleep(0.2)
    assert not searcher.loaded and searcher.device == "cuda"

    FakeIngest.started.clear()
    r = client.post("/api/resume")
    assert r.status_code == 200 and r.json()["job"]["kind"] == "ingest"
    assert FakeIngest.started.wait(10)
    assert FakeIngest.calls[-1][:2] == ("ingest", 4)
    assert client.get("/api/jobs/current").json()["paused"] is None
    assert client.post("/api/resume").status_code == 409
    monkeypatch.setattr(JobManager, "warm_after_jobs", False)    # no thread outliving the test
    finish(client)
    assert not (cfg.folders.data / "paused.json").exists()


def test_paused_job_survives_a_restart_and_other_jobs_keep_it(fake, cfg):
    client, _ = fake
    client.post("/api/backfill", json={"stage": "caption"})
    assert FakeIngest.started.wait(10)
    client.post("/api/pause")
    assert client.app.state.jobs.wait(10)
    FakeIngest.started.clear()
    client.post("/api/ingest", json={})                       # another kind: the pause stays
    assert FakeIngest.started.wait(10)
    finish(client)
    client2, _ = make_client(cfg, searcher=Searcher(cfg.folders.db_path, sidecars=cfg.folders.sidecars),
                             ingest_factory=FakeIngest)
    assert client2.get("/api/jobs/current").json()["paused"]["kind"] == "caption"
    FakeIngest.release.clear()
    FakeIngest.started.clear()
    assert client2.post("/api/resume").json()["job"]["kind"] == "caption"
    assert FakeIngest.started.wait(10)
    FakeIngest.release.set()
    assert client2.app.state.jobs.wait(10)
    assert FakeIngest.calls[-1][0] == "caption"


def test_a_job_that_ends_before_the_pause_takes_effect_leaves_nothing_paused(fake, cfg):
    client, _ = fake
    client.post("/api/ingest", json={})
    assert FakeIngest.started.wait(10)
    jobs = client.app.state.jobs
    with jobs._lock:                       # pressed as the job finished on its own
        jobs._pausing = True
    finish(client)
    cur = client.get("/api/jobs/current").json()
    assert cur["job"]["status"] == "done" and cur["paused"] is None


def test_job_option_validation_and_ids_only(fake):
    client, _ = fake
    bad = [("/api/ingest", {"until": "25:00"}), ("/api/ingest", {"until": "soon"}),
           ("/api/ingest", {"limit": -1}), ("/api/ingest", {"path": "/mnt/c"}),
           ("/api/ingest", {"command": "rm -rf /"}), ("/api/ingest", {"skip_captions": True}),
           ("/api/upgrade", {"skip_captions": False}), ("/api/upgrade", {"path": "/x"}),
           ("/api/upgrade", {"until": "25:00"}), ("/api/upgrade", {"limit": -1}),
           ("/api/backfill", {"stage": "probe"}), ("/api/backfill", {}),
           ("/api/backfill", {"stage": "embed", "path": "/x"})]
    for url, body in bad:
        assert client.post(url, json=body).status_code == 422, (url, body)
    assert FakeIngest.calls == []


def test_failed_job_is_reported_and_releases_everything(cfg, lib):
    class Boom(FakeIngest):
        def run(self, limit=None):
            raise RuntimeError("disk on fire")

    searcher = Searcher(cfg.folders.db_path, sidecars=cfg.folders.sidecars)
    client, _ = make_client(cfg, searcher=searcher, ingest_factory=Boom)
    client.post("/api/ingest", json={})
    assert client.app.state.jobs.wait(10)
    job = client.get("/api/jobs/current").json()["job"]
    assert job["status"] == "failed" and "disk on fire" in job["error"]
    assert searcher.device == "cuda"
    JobLock(cfg.folders.data).acquire("later")      # lock is free again


# ------------------------------------------------------------------ jobs (real ingest, fake models)

@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_real_ingest_job_then_searchable(cfg, media):
    client, _ = make_client(cfg, inbox_cache_seconds=0)
    drop(media["red"], cfg.folders.inbox, "red.mp4")
    assert client.get("/api/status").json()["inbox"]["ready"] == 1
    assert client.get("/api/search", params={"q": '"hello there"'}).json()["results"] == []

    r = client.post("/api/ingest", json={"limit": 10})
    assert r.status_code == 200
    assert client.app.state.jobs.wait(120)
    job = client.get("/api/jobs/current").json()["job"]
    assert job["status"] == "done" and job["counts"]["done"] == 1 and job["error"] is None

    found = client.get("/api/search", params={"q": '"hello there"'}).json()["results"]
    assert [x["file_name"] for x in found] == ["red.mp4"]
    assert client.get(found[0]["thumbnail"]).status_code == 200
    s = client.get("/api/status").json()
    assert s["inbox"]["ready"] == 0 and s["library"]["videos"] == 1
    assert s["out_of_date"] == {"transcribe": {"videos": 0}, "translate": {"videos": 0}, "audio": {"videos": 0}, "caption": {"videos": 0},
                                "subjects": {"videos": 0}, "actions": {"videos": 0}, "characters": {"videos": 0}, "names": {"videos": 0}, "embed": {"videos": 0, "clips": 0}, "videos": 0}
    listed = client.get("/api/jobs", params={"limit": 5}).json()["jobs"]
    assert listed[0]["kind"] == "ingest" and listed[0]["status"] == "done"
    assert listed[0]["counts"]["done"] == 1
    assert client.get("/api/jobs", params={"limit": 0}).status_code == 422


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_ingest_progress_callback(cfg, media):
    from videosearch.ingest import Ingest

    drop(media["red"], cfg.folders.inbox, "red.mp4")
    events = []
    con = db.connect(cfg.folders.db_path)
    Ingest(cfg, con, progress=events.append).run()
    con.close()
    stages = [e["stage"] for e in events]
    assert stages[0] == "register" and "embed" in stages and "caption" in stages
    assert {"stage": "embed", "done": 0, "total": 1, "file": None} in events
    assert {"stage": "embed", "done": 0, "total": 1, "file": "red.mp4"} in events
    assert {"stage": "embed", "done": 1, "total": 1, "file": None} in events


def test_progress_callback_errors_do_not_stop_a_run(cfg):
    from videosearch.ingest import Ingest

    def bad(event):
        raise RuntimeError("page gone")

    con = db.connect(cfg.folders.db_path)
    r = Ingest(cfg, con, progress=bad).run()
    con.close()
    assert r.done == 0 and r.failed == 0


# ------------------------------------------------------------------ idle unload

def test_idle_unload_background_task(cfg, lib):
    cfg2 = dataclasses.replace(cfg, search=SearchCfg(idle_unload_minutes=1))
    searcher = Searcher(cfg.folders.db_path, sidecars=cfg.folders.sidecars)
    app = create_app(cfg2, searcher=searcher, idle_check_seconds=0.05)
    with TestClient(app, base_url=BASE) as client:          # the context runs the app's lifespan
        client.get("/api/search", params={"q": "fox"})
        assert searcher.loaded
        time.sleep(0.2)
        assert searcher.loaded                              # used just now: stays
        searcher.last_used = time.time() - 120
        for _ in range(100):
            if not searcher.loaded:
                break
            time.sleep(0.05)
        assert not searcher.loaded
        assert client.get("/api/search", params={"q": "fox"}).json()["results"]   # reloads lazily
        assert searcher.loaded


def test_idle_unload_disabled_with_zero_minutes(cfg, lib):
    cfg2 = dataclasses.replace(cfg, search=SearchCfg(idle_unload_minutes=0))
    searcher = Searcher(cfg.folders.db_path, sidecars=cfg.folders.sidecars)
    app = create_app(cfg2, searcher=searcher, idle_check_seconds=0.02)
    with TestClient(app, base_url=BASE) as client:
        client.get("/api/search", params={"q": "fox"})
        searcher.last_used = time.time() - 10_000
        time.sleep(0.2)
        assert searcher.loaded


# ------------------------------------------------------------------ lightweight start-up (autostart)

def test_startup_loads_no_model_and_starts_no_job(cfg, lib, monkeypatch):
    from videosearch import embed

    def no_model(*a, **k):
        raise AssertionError("a model was loaded at start-up")

    monkeypatch.setattr(embed, "load_model", no_model)
    calls = []

    def factory(*a, **k):
        calls.append(1)
        raise AssertionError("ingest started at start-up")

    ready = [p.name for p in cfg.folders.inbox.iterdir()]
    searcher = Searcher(cfg.folders.db_path, sidecars=cfg.folders.sidecars)
    app = create_app(cfg, searcher=searcher, ingest_factory=factory, idle_check_seconds=0.02)
    with TestClient(app, base_url=BASE) as client:
        time.sleep(0.1)                                   # let the background tasks run
        assert not searcher.loaded and searcher._embedder is None
        assert client.get("/api/jobs/current").json().get("running") in (False, None)
        status = client.get("/api/status").json()
        assert status["model"]["loaded"] is False and status["job"]["running"] is False
    assert calls == []
    assert [p.name for p in cfg.folders.inbox.iterdir()] == ready   # inbox untouched


def test_windows_exe_found_without_windows_folders_on_path(tmp_path, monkeypatch):
    # Under systemd the Windows folders are not on PATH; the launcher falls back to them.
    from videosearch import winopen
    (tmp_path / "powershell.exe").write_text("")
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setattr(winopen, "WINDOWS_EXE_DIRS", (str(tmp_path / "nope"), str(tmp_path)))
    assert winopen.find_windows_exe("powershell.exe") == str(tmp_path / "powershell.exe")
    assert winopen.find_windows_exe("missing.exe") == "missing.exe"


def test_static_manifest_and_icons_types(cfg):
    client, _ = make_client(cfg)
    expect = {"/manifest.webmanifest": "application/manifest+json", "/icon.svg": "image/svg+xml",
              "/icon-192.png": "image/png", "/icon-512.png": "image/png",
              "/icon-maskable-512.png": "image/png", "/apple-touch-icon.png": "image/png"}
    for path, ctype in expect.items():
        r = client.get(path)
        assert r.status_code == 200 and r.headers["content-type"].split(";")[0] == ctype, path
        assert r.headers["cache-control"] == "no-cache"
    icons = client.get("/manifest.webmanifest").json()["icons"]
    assert {i["purpose"] for i in icons} == {"any", "maskable"}
    for i in icons:
        assert client.get(i["src"]).status_code == 200


def test_display_path_maps_drive_mounts_without_a_subprocess(monkeypatch):
    from videosearch import winopen
    monkeypatch.setattr(winopen, "to_windows_path",
                        lambda p: (_ for _ in ()).throw(AssertionError("no wslpath call")))
    assert display_path("/mnt/c/Users/<you>/Videos/a b (2).mp4") == "C:\\Users\\<you>\\Videos\\a b (2).mp4"
    assert display_path("/mnt/d") == "D:\\"
    assert display_path("E:\\v.mp4") == "E:\\v.mp4" and display_path("") == ""


def test_display_path_other_paths_use_wslpath_and_fall_back(monkeypatch):
    from videosearch import winopen
    winopen._converted.cache_clear()
    monkeypatch.setattr(winopen, "to_windows_path", lambda p: "\\\\wsl.localhost\\d" + p.replace("/", "\\"))
    assert display_path("/srv/v.mp4") == "\\\\wsl.localhost\\d\\srv\\v.mp4"
    winopen._converted.cache_clear()
    def fail(p):
        raise LaunchError("no wslpath")
    monkeypatch.setattr(winopen, "to_windows_path", fail)
    assert display_path("/srv/w.mp4") == "/srv/w.mp4"
    winopen._converted.cache_clear()


# ------------------------------------------------------------------ failed files

def _failed_file(cfg, name, stage, tb_last, stamp="2026-01-02T03:04:05+00:00"):
    f = cfg.folders.failed / name
    f.write_bytes(b"bad")
    f.with_name(name + ".log").write_text(
        f"file:  {name}\nstage: {stage}\ntime:  {stamp}\n\nTraceback (most recent call last):\n"
        f'  File "<you>/x.py", line 1, in run\n    boom()\n{tb_last}\n', encoding="utf-8")
    return f


def test_failed_lists_rows_rowless_files_and_skips_retried(cfg):
    cfg.folders.failed.mkdir(parents=True, exist_ok=True)
    con = db.connect(cfg.folders.db_path)
    f1 = _failed_file(cfg, "one.mp4", "probe", "RuntimeError: ffprobe: no video stream")
    v = add_video(con, "one.mp4", status="failed", path=str(f1))
    con.execute("UPDATE videos SET error=? WHERE id=?",
                ("probe: RuntimeError: ffprobe: no video stream\nmore detail", v))
    _failed_file(cfg, "two.mkv", "register", "OSError: [Errno 5] read error")   # no row
    # a failed row whose file was moved back to the inbox: not listed
    add_video(con, "back.mp4", status="failed", path=str(cfg.folders.failed / "back.mp4"))
    con.commit()
    con.close()
    client, _ = make_client(cfg)
    d = client.get("/api/failed").json()
    assert d["count"] == 2
    by = {x["file_name"]: x for x in d["files"]}
    assert set(by) == {"one.mp4", "two.mkv"}
    one = by["one.mp4"]
    assert one["video_id"] == v and one["stage"] == "probe"
    assert one["reason"] == "RuntimeError: ffprobe: no video stream"
    assert one["failed_at"] == "2026-01-02T03:04:05+00:00"
    assert one["windows_path"] == display_path(str(cfg.folders.failed / "one.mp4"))
    assert "Traceback" in one["log"] and "Traceback" not in one["reason"]
    two = by["two.mkv"]
    assert two["video_id"] is None and two["stage"] == "register"
    assert two["reason"] == "OSError: [Errno 5] read error"
    # the library count goes by the same rule: the row whose file was put back is not counted
    assert client.get("/api/status").json()["library"]["failed"] == 1


def test_failed_without_log_or_files_and_explorer_by_id(cfg):
    client, spy = make_client(cfg)
    assert client.get("/api/failed").json() == {"files": [], "count": 0}
    (cfg.folders.failed / "x.mp4").write_bytes(b"1")
    item = client.get("/api/failed").json()["files"][0]
    assert item["reason"].startswith("unknown") and item["log"] is None
    assert client.post("/api/failed/" + item["id"] + "/explorer").json() == {"ok": True}
    assert len(spy.commands) == 1
    assert client.post("/api/failed/nope/explorer").status_code == 404
