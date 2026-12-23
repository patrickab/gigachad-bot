"""The `imported_threads` record: found by thread and path, gone with the thread's ownership."""

from pathlib import Path

import pytest

from lib.thread_imports import ImportedThread, ThreadImports
from lib.thread_owners import ThreadOwners
from tests.conftest import create_user
from tests.support.thread_imports import record_import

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
    record_import(postgres_pool, _continued())
    record_import(postgres_pool, read_only)

    assert imports.by_thread("continued") == _continued()
    assert imports.by_path(Path("/x/omp.jsonl")) == read_only
    assert imports.by_threads(["continued", "pi-import:abc", "other"]) == {
        "continued": _continued(),
        "pi-import:abc": read_only,
    }
    assert imports.by_thread("other") is None
    assert imports.by_path(Path("/nowhere.jsonl")) is None


def test_the_record_disappears_with_the_threads_ownership(postgres_pool, owners):
    imports = ThreadImports(postgres_pool)
    record_import(postgres_pool, _continued())

    owners.forget("continued")

    assert imports.by_thread("continued") is None
    assert imports.by_path(SESSION_PATH) is None
