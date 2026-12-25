"""The UI at the host's own address (`backend.ui`)."""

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
