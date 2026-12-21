"""The `imported_threads` record: found by thread and path, one record per file, gone with the thread's ownership."""

import json
from pathlib import Path

import pytest

from lib import engine
from lib.thread_imports import DuplicateImport, ImportedThread, ThreadImports, with_imported
from lib.thread_owners import ThreadOwners
from tests.conftest import create_user

pytestmark = pytest.mark.usefixtures("clean_database")

SESSION_PATH = Path("/home/me/.pi/agent/sessions/--repo--/2026-11-01_abc.jsonl")


@pytest.fixture
def owners(postgres_pool) -> ThreadOwners:
    owners = ThreadOwners(postgres_pool, create_user(postgres_pool))
    for thread_id in ("continued", "pi-import:abc", "other"):
        owners.register(thread_id)
    return owners


def _continued(path: Path = SESSION_PATH, thread_id: str = "continued") -> ImportedThread:
    return ImportedThread(thread_id, "pi", path, continuable=True, history_end_item_id="item-7")


def test_a_record_is_found_by_thread_and_by_path(postgres_pool, owners):
    imports = ThreadImports(postgres_pool)
    read_only = ImportedThread("pi-import:abc", "omp", Path("/x/omp.jsonl"), False, None, archived=True)
    imports.record(_continued())
    imports.record(read_only)

    assert imports.by_thread("continued") == _continued()
    assert imports.by_path(Path("/x/omp.jsonl")) == read_only
    assert imports.by_threads(["continued", "pi-import:abc", "other"]) == {
        "continued": _continued(),
        "pi-import:abc": read_only,
    }
    assert imports.by_thread("other") is None
    assert imports.by_path(Path("/nowhere.jsonl")) is None


def test_a_second_record_of_a_path_is_rejected(postgres_pool, owners):
    imports = ThreadImports(postgres_pool)
    imports.record(_continued())

    with pytest.raises(DuplicateImport):
        imports.record(_continued(thread_id="other"))
    assert imports.by_thread("other") is None


def _engine_summary(updated_at: str) -> engine.ThreadSummary:
    return engine.ThreadSummary(
        thread_id="continued",
        title=None,
        cwd="/repo",
        harness="pi",
        model=engine.ModelRef(harness="pi", model="m"),
        created_at="2026-11-01T09:00:00Z",
        updated_at=updated_at,
        status="idle",
        archived=False,
        pinned=False,
    )


@pytest.mark.parametrize(
    ("engine_updated_at", "listed_updated_at"),
    [
        ("2026-11-01T10:00:00Z", "2026-11-02T08:00:00.000Z"),
        ("2026-11-03T10:00:00Z", "2026-11-03T10:00:00Z"),
    ],
)
def test_a_continuable_import_is_listed_at_the_later_of_engine_and_original_file(
    tmp_path, engine_updated_at, listed_updated_at
):
    original = tmp_path / "2026-11-01_abc.jsonl"
    entries = [
        {"type": "session", "version": 3, "id": "abc", "cwd": "/repo", "timestamp": "2026-11-01T09:00:00Z"},
        {"type": "message", "id": "e1", "timestamp": "2026-11-02T08:00:00.000Z"},
    ]
    original.write_text("".join(json.dumps(entry) + "\n" for entry in entries))

    listed = with_imported(_engine_summary(engine_updated_at), _continued(original))

    assert listed.updated_at == listed_updated_at


def test_the_record_disappears_with_the_threads_ownership(postgres_pool, owners):
    imports = ThreadImports(postgres_pool)
    imports.record(_continued())

    owners.forget("continued")

    assert imports.by_thread("continued") is None
    assert imports.by_path(SESSION_PATH) is None
