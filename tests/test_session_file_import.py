"""Importing a Pi or OMP session file as a thread (`lib.thread_imports.import_session_file`) over a faked `lib.engine`."""

import json
from pathlib import Path
from typing import Any

import pytest

from lib import engine
from lib.thread_configs import Deviations, ThreadConfig, ThreadConfigs
from lib.thread_imports import ThreadImports, import_session_file
from lib.thread_owners import ThreadOwners
from tests.conftest import create_user

pytestmark = pytest.mark.usefixtures("clean_database")

ENGINE_THREAD = "engine-thread"


def _write_session(
    path: Path,
    session_id: str,
    *entries: dict[str, Any],
    title_line: str | None = None,
    imported_from: str | None = None,
) -> Path:
    header = {"type": "session", "version": 3, "id": session_id, "timestamp": "2026-01-01T10:00:00Z", "cwd": "/repo"}
    if imported_from is not None:
        header["importedFrom"] = imported_from
    lines = [] if title_line is None else [{"type": "title", "v": 1, "title": title_line}]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(line) + "\n" for line in (*lines, header, *entries)))
    return path


def _summary(thread_id: str) -> engine.ThreadSummary:
    return engine.ThreadSummary(
        thread_id=thread_id,
        title=None,
        cwd="/repo",
        harness="pi",
        model=engine.ModelRef(harness="pi", model="anthropic/sonnet"),
        created_at="2026-11-19T10:00:00Z",
        updated_at="2026-11-19T10:00:00Z",
        status="idle",
        archived=False,
        pinned=False,
    )


class FakeEngine:
    """Imports every file as `ENGINE_THREAD`, or refuses every one when `refuses` is set."""

    def __init__(self) -> None:
        self.refuses = False
        self.imported_files: list[Path] = []

    async def import_session(self, file: Path) -> engine.ThreadSummary:
        if self.refuses:
            raise engine.EngineRejected(422, "cwd does not exist", "invalid")
        self.imported_files.append(file)
        return _summary(ENGINE_THREAD)

    async def get_thread(self, thread_id: str) -> engine.ThreadSummary:
        return _summary(thread_id)

    async def items(self, thread_id: str) -> list[engine.Item]:
        return [{"id": "projected", "type": "assistant", "text": "old"}]

    async def set_archived(self, thread_id: str, archived: bool) -> None:
        pass


@pytest.fixture
def fake(monkeypatch) -> FakeEngine:
    fake = FakeEngine()
    for name in ("import_session", "get_thread", "items", "set_archived"):
        monkeypatch.setattr(engine, name, getattr(fake, name))
    return fake


@pytest.fixture
def owners(postgres_pool, monkeypatch, tmp_path: Path) -> ThreadOwners:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    return ThreadOwners(postgres_pool, create_user(postgres_pool))


async def _import(path: Path, owners: ThreadOwners, postgres_pool):
    return await import_session_file(path, owners, ThreadImports(postgres_pool), is_read_only_when_refused=True)


async def test_a_second_import_of_a_path_returns_its_thread(fake, owners, postgres_pool, tmp_path):
    session_file = _write_session(tmp_path / "live.jsonl", "live")

    first = await _import(session_file, owners, postgres_pool)
    second = await _import(session_file, owners, postgres_pool)

    assert first.thread_id == second.thread_id == ENGINE_THREAD
    assert ThreadImports(postgres_pool).by_thread(ENGINE_THREAD).native_session_id() == "live"
    assert len(fake.imported_files) == 1
    assert owners.owned() == [ENGINE_THREAD]


async def test_an_import_records_the_coding_role_on_the_imported_model(fake, owners, postgres_pool, tmp_path):
    await _import(_write_session(tmp_path / "live.jsonl", "live"), owners, postgres_pool)

    expected = ThreadConfig(role="coding", deviations=Deviations(harness="pi", model="anthropic/sonnet"))
    assert ThreadConfigs(postgres_pool).get(ENGINE_THREAD) == expected


async def test_an_import_keeps_a_record_its_thread_already_has(fake, owners, postgres_pool, tmp_path):
    existing = ThreadConfig(role="workbench-markdown", deviations=Deviations())
    owners.register(ENGINE_THREAD)
    ThreadConfigs(postgres_pool).create(ENGINE_THREAD, existing)

    await _import(_write_session(tmp_path / "live.jsonl", "live"), owners, postgres_pool)

    assert ThreadConfigs(postgres_pool).get(ENGINE_THREAD) == existing


async def test_an_omp_file_is_imported_through_its_pi_translation(fake, owners, postgres_pool, tmp_path):
    omp_file = _write_session(
        tmp_path / "omp.jsonl",
        "omp",
        {"type": "model_change", "id": "m1", "parentId": None, "model": "anthropic/opus"},
        {"type": "credential_pin", "id": "c1", "parentId": "m1"},
        {"type": "message", "id": "u1", "parentId": "c1", "message": {"role": "user", "content": "hi"}},
        title_line="OMP title",
    )

    imported = await _import(omp_file, owners, postgres_pool)

    translated = [json.loads(line) for line in fake.imported_files[0].read_text().splitlines()]
    assert fake.imported_files[0] != omp_file
    assert translated[0] == {"type": "session", "version": 3, "id": "omp", "timestamp": "2026-01-01T10:00:00Z", "cwd": "/repo"}
    assert [(entry["id"], entry["parentId"]) for entry in translated[1:]] == [("m1", None), ("u1", "m1")]
    assert (translated[1]["provider"], translated[1]["modelId"]) == ("anthropic", "opus")
    assert (imported.source, imported.path, imported.continuable) == ("omp", omp_file, True)
    assert ThreadImports(postgres_pool).by_path(omp_file).history_end_item_id == "projected"


async def test_an_engine_refusal_yields_the_read_only_pi_import_thread(fake, owners, postgres_pool, tmp_path):
    fake.refuses = True
    session_file = _write_session(tmp_path / "sessions-archive" / "old.jsonl", "old")

    imported = await _import(session_file, owners, postgres_pool)

    assert imported.thread_id == "pi-import:old"
    assert (imported.continuable, imported.archived) == (False, True)
    assert ThreadImports(postgres_pool).by_thread("pi-import:old").native_session_id() == "old"
    assert owners.owned() == ["pi-import:old"]
