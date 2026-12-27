"""What `factory/preview_seed.py` leaves in a claimed app's empty database and data folder.

The script runs as the claim runs it, a process of its own with the preview's environment, on a database of the test's own.
"""

from base64 import urlsafe_b64decode
from collections.abc import Iterator
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4

import psycopg
from psycopg.conninfo import make_conninfo
from psycopg_pool import ConnectionPool
import pytest

from lib.content.chat_store import ChatStore
from lib.content.project_store import ProjectStore
from lib.host_files.file_roots import FileRoots
from lib.host_files.file_roots_repository import PostgresFileRootRepository
from lib.previews.preview_plans import FedFolders
from lib.storage.changes import UserScope
from lib.storage.identity_store import resolve_user
from lib.storage.postgres_data_store import PostgresDataStore
from lib.threads.thread_owners import ThreadOwners
from tests.support.git import git
from tests.support.processes import requires_proc

ROOT = Path(__file__).resolve().parents[1]
LOGIN = "factory-preview"

# The seed writes its sample plan with bun.
pytestmark = [requires_proc, pytest.mark.skipif(shutil.which("bun") is None, reason="needs bun")]


@pytest.fixture
def empty_database_url(worker_database_url: str | None) -> Iterator[str]:
    if not worker_database_url:
        pytest.skip("POSTGRES_TEST_DATABASE_URL is required for Postgres-backed tests")
    name = f"preview_seed_{uuid4().hex}"
    with psycopg.connect(worker_database_url, autocommit=True) as admin:
        admin.execute(f"CREATE DATABASE {name}")
        try:
            yield make_conninfo(worker_database_url, dbname=name)
        finally:
            admin.execute(f"DROP DATABASE {name} WITH (FORCE)")


def run_seed(environment: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "factory/preview_seed.py"], cwd=ROOT, env={**os.environ, "PYTHONPATH": "src", **environment},
        capture_output=True, text=True, timeout=60, check=False,
    )


def payload_of(link: dict[str, str]) -> dict[str, str]:
    encoded = link["path"].removeprefix("?open=")
    return json.loads(urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)))


def ask_factory(data_folder: Path, owner_home: Path, action: str, repository: str) -> dict:
    """What the claimed app's `factory` command answers about *repository*."""
    command = FedFolders(data_folder, data_folder / "memory_store").stand_in
    completed = subprocess.run(
        [str(command), action, json.dumps({"repo": repository}), "--call"],
        env={"PATH": os.environ["PATH"], "HOME": str(owner_home)}, capture_output=True, text=True, timeout=60, check=True,
    )
    return json.loads(completed.stdout)["result"]


def read_session(session_file: Path) -> tuple[dict, list[dict]]:
    header, *entries = [json.loads(line) for line in session_file.read_text().splitlines()]
    return header, entries


def test_an_empty_app_gets_a_mounted_repository_documents_and_owned_threads(empty_database_url: str, tmp_path: Path):
    data_folder, engine_folder, owner_home = tmp_path / "data", tmp_path / "data" / "engine", tmp_path / "home"
    data_folder.mkdir()
    owner_home.mkdir()

    completed = run_seed({
        "GIGACHAD_DATABASE_URL": empty_database_url,
        "GIGACHAD_BASE_DIR": str(data_folder),
        "GIGACHAD_DEV_USER": LOGIN,
        "GIGACHAD_ENGINE_DIR": str(engine_folder),
        "MEMORY_STORE_ROOT": str(data_folder / "memory_store"),
        "HOME": str(owner_home),
        "XDG_STATE_HOME": str(owner_home / "state"),
        "PI_CODING_AGENT_DIR": str(owner_home / "agent"),
    })

    assert completed.returncode == 0, completed.stderr
    with ConnectionPool(empty_database_url, min_size=1) as pool:
        scope = UserScope(pool, resolve_user(pool, LOGIN, device_id=None))
        (repository,) = FileRoots(repository=PostgresFileRootRepository(scope)).roots()
        documents = PostgresDataStore(scope)
        projects = ProjectStore(ChatStore(data_store=documents), rename=lambda *_: None)
        (document,) = projects.list_all_files()
        thread_ids = set(ThreadOwners(pool, scope.user_id).listed())

        assert git(Path(repository), "rev-list", "--count", "HEAD") == "1"
        assert git(Path(repository), "status", "--porcelain").split() == ["M", "converter.py"]
        assert Path(document).is_relative_to(data_folder)

    sessions = [read_session(path) for path in (engine_folder / "sessions").glob("*/*.jsonl")]
    assert len(sessions) == 3
    assert {header["id"] for header, _ in sessions} == thread_ids
    for header, entries in sessions:
        assert header["cwd"] == repository
        assert [entry["parentId"] for entry in entries] == [None, *(entry["id"] for entry in entries[:-1])]
    last_stop_reasons = sorted(entries[-1]["message"]["stopReason"] for _, entries in sessions)
    assert last_stop_reasons == ["error", "stop", "stop"]

    waves = ask_factory(data_folder, owner_home, "waves.list", repository)["waves"]
    assert sorted(wave["stage"] for wave in waves) == ["blocked", "building", "merged"]
    assert ask_factory(data_folder, owner_home, "config.get", repository)["exists"]
    assert git(Path(repository), "ls-files", "factory.yaml") == "factory.yaml"

    payloads = [payload_of(link) for link in json.loads((data_folder / "links.json").read_text())]
    assert [payload["kind"] for payload in payloads[:4]] == ["workbench", "thread", "diff", "factory"]
    assert {payload["thread_id"] for payload in payloads if payload["kind"] == "thread"} == thread_ids
    for payload in payloads:
        match payload["kind"]:
            case "thread":
                assert payload["cwd"] == repository
            case "diff" | "factory":
                assert payload["path"] == repository
            case "workbench" | "document":
                assert Path(payload["path"]).is_file()
            case kind:
                pytest.fail(f"Unknown kind of link: {kind}")
    assert not list(owner_home.iterdir()), "the seed wrote into the owner's home"


@pytest.mark.parametrize("missing_name", ["GIGACHAD_ENGINE_DIR", "MEMORY_STORE_ROOT"])
def test_a_missing_variable_is_named(tmp_path: Path, missing_name: str):
    completed = run_seed({
        "GIGACHAD_DATABASE_URL": "postgresql://unused.invalid/unused",
        "GIGACHAD_BASE_DIR": str(tmp_path),
        "GIGACHAD_DEV_USER": LOGIN,
        "GIGACHAD_ENGINE_DIR": str(tmp_path / "engine"),
        "MEMORY_STORE_ROOT": str(tmp_path / "memory_store"),
        missing_name: "",
    })

    assert completed.returncode != 0
    assert missing_name in completed.stderr
    assert not list(tmp_path.iterdir())
