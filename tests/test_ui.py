"""The UI at the host's own address (`backend.ui`)."""

import gzip
import os
from pathlib import Path
import runpy

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from backend.ui import UiFiles


@pytest.fixture
def ui(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    app = FastAPI()
    app.mount("/", UiFiles())
    return TestClient(app), tmp_path / "gigachad-bot/ui"


def build(folder, commit):
    (folder / commit / "_next/static").mkdir(parents=True)
    (folder / commit / "index.html").write_text(f"home {commit}")
    (folder / commit / "share.html").write_text("share")
    (folder / commit / "_next/static/app.js").write_text("js")
    link = folder / "current"
    link.unlink(missing_ok=True)
    link.symlink_to(commit)


def test_serves_the_build_a_deploy_switched_to_without_a_restart(ui):
    client, folder = ui
    assert client.get("/").status_code == 404
    build(folder, "a")
    assert client.get("/").text == "home a"
    build(folder, "b")
    assert client.get("/").text == "home b"


def test_pages_are_checked_anew_and_hashed_files_kept(ui):
    client, folder = ui
    build(folder, "a")
    page = client.get("/share")
    assert (page.text, page.headers["cache-control"]) == ("share", "no-cache")
    assert "immutable" in client.get("/_next/static/app.js").headers["cache-control"]


def test_serves_nothing_outside_the_build(ui):
    client, folder = ui
    build(folder, "a")
    (folder / "secret.html").write_text("secret")
    for path in ("/../secret", "/%2e%2e/secret", "/%2e%2e/secret.html"):
        assert client.get(path).status_code == 404


def test_an_unknown_api_path_answers_json(ui):
    client, folder = ui
    build(folder, "a")
    (folder / "a/404.html").write_text("no such page")
    assert client.get("/none").text == "no such page"
    assert client.get("/api/none").json() == {"detail": "Not Found"}


def test_an_open_page_loads_its_files_from_a_former_build(ui):
    client, folder = ui
    build(folder, "1-a")
    (folder / "1-a/_next/static/lazy.js").write_text("lazy")
    (folder / "1-a/old.html").write_text("old page")
    build(folder, "2-b")
    lazy = client.get("/_next/static/lazy.js")
    assert (lazy.text, "immutable" in lazy.headers["cache-control"]) == ("lazy", True)
    assert client.get("/old").status_code == 404


def test_a_missing_file_is_not_kept_by_the_browser(ui):
    client, folder = ui
    build(folder, "1-a")
    (folder / "1-a/404.html").write_text("no such page")
    missing = client.get("/_next/static/gone.js")
    assert (missing.status_code, missing.headers["cache-control"]) == (404, "no-cache")


COMPRESS_UI = Path(__file__).parents[1] / "scripts/compress_ui.py"
SCRIPT = "x = 1;" * 1000


def compressed_build(folder, commit, former=None):
    build(folder, commit)
    (folder / commit / "_next/static/app.js").write_text(SCRIPT)
    (folder / commit / "sea.webm").write_bytes(b"sea" * 1000)
    compress = runpy.run_path(str(COMPRESS_UI))["main"]
    compress(folder / commit, former and folder / former)


@pytest.mark.parametrize(
    ("accepted", "sent"), [("gzip, deflate, br", "br"), ("gzip", "gzip"), ("br;q=0, gzip", "gzip"), ("identity", None)]
)
def test_sends_the_compressed_copy_a_browser_accepts(ui, accepted, sent):
    client, folder = ui
    compressed_build(folder, "1-a")
    script = client.get("/_next/static/app.js", headers={"Accept-Encoding": accepted})
    assert (script.text, script.headers.get("content-encoding"), script.headers["vary"]) == (SCRIPT, sent, "Accept-Encoding")
    assert script.headers["content-type"].startswith("text/javascript")
    assert (int(script.headers["content-length"]) < len(SCRIPT)) == (sent is not None)

    again = client.get(
        "/_next/static/app.js", headers={"Accept-Encoding": accepted, "If-None-Match": script.headers["etag"]}
    )
    assert (again.status_code, again.headers["vary"]) == (304, "Accept-Encoding")


def test_a_range_counts_the_bytes_of_the_file_itself(ui):
    client, folder = ui
    compressed_build(folder, "1-a")
    part = client.get("/_next/static/app.js", headers={"Accept-Encoding": "br", "Range": "bytes=0-4"})
    assert (part.status_code, part.content, "content-encoding" in part.headers) == (206, SCRIPT[:5].encode(), False)


def test_an_unchanged_file_is_not_sent_again_after_a_deploy(ui):
    client, folder = ui
    compressed_build(folder, "1-a")
    for name in ("sea.webm", "_next/static/app.js", "_next/static/app.js.br"):
        os.utime(folder / "1-a" / name, (1000, 1000))
    before = {path: client.get(path).headers["etag"] for path in ("/sea.webm", "/_next/static/app.js")}
    compressed_build(folder, "2-b", former="1-a")
    for path, etag in before.items():
        assert client.get(path, headers={"If-None-Match": etag}).status_code == 304

    (folder / "2-b/sea.webm").write_bytes(b"new" * 1000)
    assert client.get("/sea.webm", headers={"If-None-Match": before["/sea.webm"]}).status_code == 200


def test_a_changed_file_gets_copies_of_its_own(ui):
    client, folder = ui
    compressed_build(folder, "1-a")
    build(folder, "2-b")
    (folder / "2-b/index.html").write_text("changed" * 1000)
    runpy.run_path(str(COMPRESS_UI))["main"](folder / "2-b", folder / "1-a")
    assert client.get("/", headers={"Accept-Encoding": "br"}).text == "changed" * 1000
    assert gzip.decompress((folder / "2-b/index.html.gz").read_bytes()) == b"changed" * 1000
