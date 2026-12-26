"""The `imported_threads` record and the original files behind it.

- A record is found by thread and by its original's session id and is gone with the thread's ownership
- Lists open only the originals of listed threads, and parse a file again only after it changed
"""

import json
from pathlib import Path

import psycopg
import pytest

from lib.threads.thread_imports import ImportedThread, ThreadImports, hidden_original_ids, read_only_summary
from lib.threads.thread_owners import CHANGES_CHANNEL, ThreadOwners
from tests.support.database import clean_database_fixture, create_user, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.thread_imports import record_import
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

pytestmark = pytest.mark.usefixtures("clean_database")

SESSION_PATH = Path("/home/me/.pi/agent/sessions/--repo--/2026-11-01_abc.jsonl")
SYNCED_AT = "2026-01-01T10:00:00.000Z"
LATER = "2026-01-02T10:00:00.000Z"


@pytest.fixture
def owners(postgres_pool) -> ThreadOwners:
    owners = ThreadOwners(postgres_pool, create_user(postgres_pool))
    for thread_id in ("continued", "pi-import:abc", "other"):
        owners.register(thread_id)
    return owners


def _continued(path: Path = SESSION_PATH, thread_id: str = "continued") -> ImportedThread:
    return ImportedThread(thread_id, "pi", path, continuable=True, history_end_item_id="item-7")


def _write_original(directory: Path, session_id: str, *entry_times: str) -> Path:
    """A session file named as Pi names it, with one entry per time."""
    path = directory / f"2026-01-01T10-00-00-000Z_{session_id}.jsonl"
    header = {"type": "session", "version": 3, "id": session_id, "timestamp": SYNCED_AT, "cwd": "/repo"}
    entries = [{"type": "session_info", "id": at, "parentId": None, "timestamp": at, "name": at} for at in entry_times]
    path.write_text("".join(json.dumps(line) + "\n" for line in (header, *entries)))
    return path


@pytest.fixture
def opened_files(monkeypatch) -> list[Path]:
    """Every file opened from now on, in order."""
    opened: list[Path] = []
    open_file = Path.open

    def recording_open(path: Path, *args, **kwargs):
        opened.append(path)
        return open_file(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", recording_open)
    return opened


def test_a_record_is_found_by_thread_and_by_original(postgres_pool, owners):
    imports = ThreadImports(postgres_pool)
    read_only = ImportedThread("pi-import:abc", "omp", Path("/x/omp.jsonl"), False, None, archived=True)
    record_import(postgres_pool, _continued())
    record_import(postgres_pool, read_only)

    assert imports.by_thread("continued") == _continued()
    assert imports.of_originals(["abc", "unknown"]) == [("abc", _continued())]
    assert imports.by_threads(["continued", "pi-import:abc", "other"]) == {
        "continued": _continued(),
        "pi-import:abc": read_only,
    }
    assert imports.by_thread("other") is None


def test_archiving_reaches_a_listener_on_another_connection(postgres_pool, owners, database_url):
    record_import(postgres_pool, ImportedThread("pi-import:abc", "pi", SESSION_PATH, False, None))
    with psycopg.connect(database_url, autocommit=True) as listener:
        listener.execute(f"LISTEN {CHANGES_CHANNEL}")

        ThreadImports(postgres_pool).set_archived("pi-import:abc", True)

        announced = [notification.payload for notification in listener.notifies(timeout=5, stop_after=1)]
    assert announced == ["pi-import:abc"]


def test_the_record_disappears_with_the_threads_ownership(postgres_pool, owners):
    imports = ThreadImports(postgres_pool)
    record_import(postgres_pool, _continued())

    owners.forget("continued")

    assert imports.by_thread("continued") is None
    assert imports.of_originals(["abc"]) == []


def test_only_the_originals_of_listed_threads_are_opened_and_again_only_after_a_change(
    postgres_pool, owners, tmp_path, opened_files
):
    imports = ThreadImports(postgres_pool)
    listed_file = _write_original(tmp_path, "listed", SYNCED_AT)
    unlisted_file = _write_original(tmp_path, "unlisted", SYNCED_AT)
    for thread_id, path in (("continued", listed_file), ("other", unlisted_file)):
        record_import(postgres_pool, ImportedThread(thread_id, "pi", path, True, None, synced_last_entry=SYNCED_AT))

    opened_files.clear()
    assert hidden_original_ids(imports, ["listed", "no-import"]) == {"listed"}
    assert set(opened_files) == {listed_file}

    opened_files.clear()
    assert hidden_original_ids(imports, ["listed", "no-import"]) == {"listed"}
    assert opened_files == []

    _write_original(tmp_path, "listed", SYNCED_AT, LATER)
    assert hidden_original_ids(imports, ["listed", "no-import"]) == set()


def test_a_read_only_import_is_parsed_again_only_after_its_file_changed(tmp_path, opened_files):
    path = _write_original(tmp_path, "abc", SYNCED_AT)
    read_only = ImportedThread("pi-import:abc", "pi", path, False, None)
    first = read_only_summary(read_only)

    opened_files.clear()
    assert read_only_summary(read_only) == first
    assert opened_files == []

    _write_original(tmp_path, "abc", SYNCED_AT, LATER)
    changed = read_only_summary(read_only)
    assert changed is not None
    assert changed.updated_at == LATER


def test_a_gone_original_is_hidden_only_by_a_read_only_import(postgres_pool, owners, tmp_path):
    record_import(postgres_pool, _continued(tmp_path / "2026_continued-gone.jsonl"))
    record_import(postgres_pool, ImportedThread("pi-import:abc", "pi", tmp_path / "2026_abc.jsonl", False, None))

    assert hidden_original_ids(ThreadImports(postgres_pool), ["continued-gone", "abc"]) == {"abc"}
