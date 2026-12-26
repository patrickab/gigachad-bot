"""`GET /api/pi/files`: the composer's `@` completion is answered by the backend from the session folder's files."""

import subprocess

from fastapi.testclient import TestClient
import pytest

from backend.identity import get_request_identity
from backend.routes.deps import get_file_roots
from backend.routes.pi import router
import config
from lib.threads import repository_index
from tests.support.file_roots import mounted_roots
from tests.support.routes import request_identity, route_client
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401


@pytest.fixture
def app_repository(tmp_path, monkeypatch):
    root = tmp_path / "git"
    repository = root / "app"
    repository.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(repository)], check=True)
    monkeypatch.setattr(repository_index, "HOME", tmp_path)
    monkeypatch.setattr(repository_index, "DEV_ROOT", tmp_path / "dev")
    monkeypatch.setattr(repository_index, "REPOSITORIES_ROOT", root)
    return repository


def _client(*mounts) -> TestClient:
    overrides = {get_request_identity: request_identity(), get_file_roots: mounted_roots(*mounts)}
    return route_client(router, overrides=overrides)


def _write(folder, *names: str) -> None:
    for name in names:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text("")


def _paths(response) -> list[str]:
    assert response.status_code == 200, response.text
    return sorted(file["path"] for file in response.json()["files"])


def test_a_repository_lists_its_files_relative_to_the_folder_and_respects_ignore_files(app_repository):
    _write(app_repository, ".gitignore", "src/app.py", "src/.gitignore", "src/local.env", "build/out.js", "node_modules/x/index.js")
    (app_repository / ".gitignore").write_text("build/\n")
    (app_repository / "src" / ".gitignore").write_text("*.env\n")

    files = _client().get("/api/pi/files", params={"repo": "app"})

    assert _paths(files) == [".gitignore", "src/.gitignore", "src/app.py"]
    assert {file["score"] for file in files.json()["files"]} == {0}


def test_generated_map_pages_and_repomix_dumps_are_left_out(app_repository):
    _write(app_repository, "README.md", ".docs/map/src.md", ".docs/architecture.md", "repomix-output.xml")

    assert _paths(_client().get("/api/pi/files", params={"repo": "app"})) == [".docs/architecture.md", "README.md"]


def test_the_limit_cuts_the_list(app_repository):
    _write(app_repository, *(f"file{index}.txt" for index in range(5)))

    assert len(_paths(_client().get("/api/pi/files", params={"repo": "app", "limit": 2}))) == 2
    assert _client().get("/api/pi/files", params={"repo": "app", "limit": 0}).status_code == 422


def test_the_listing_stays_inside_the_folder(tmp_path):
    vault, outside = tmp_path / "vault", tmp_path / "outside"
    _write(vault, "docs/notes.md", "top.md")
    _write(outside, "secret.md")
    (vault / "docs" / "linked").symlink_to(outside, target_is_directory=True)
    client = _client(vault)

    assert _paths(client.get("/api/pi/files", params={"cwd": str(vault / "docs")})) == ["notes.md"]


def test_an_absolute_cwd_must_lie_in_the_file_roots_or_the_workbench(monkeypatch, tmp_path):
    vault, workbench, outside = tmp_path / "vault", tmp_path / "workbench", tmp_path / "outside"
    for folder in (vault / "docs", workbench / "markdown", outside):
        _write(folder, "notes.md")
    monkeypatch.setattr(config, "WORKBENCH", workbench)
    client = _client(vault)

    for folder in (vault / "docs", workbench / "markdown"):
        assert _paths(client.get("/api/pi/files", params={"cwd": str(folder)})) == ["notes.md"]
    assert client.get("/api/pi/files", params={"cwd": str(outside)}).status_code == 404
    assert client.get("/api/pi/files", params={"cwd": str(vault / "docs" / ".." / ".." / "outside")}).status_code == 404
    assert client.get("/api/pi/files", params={"cwd": str(vault / "missing")}).status_code == 404
    assert client.get("/api/pi/files", params={"cwd": "vault/docs"}).status_code == 400


def test_a_request_names_exactly_one_known_folder(app_repository):
    client = _client()

    assert client.get("/api/pi/files").status_code == 400
    assert client.get("/api/pi/files", params={"cwd": str(app_repository), "repo": "app"}).status_code == 400
    assert client.get("/api/pi/files", params={"repo": "../etc"}).status_code == 404
