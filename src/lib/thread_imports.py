"""Threads made from old Pi and OMP session files: the `imported_threads` record and what gigachad serves from it.

- Contract imported-threads. Only this module writes `imported_threads`; a record cascades away with the thread's
  ownership row (`lib.thread_owners`), so a thread is registered before it is recorded
- Continuable imports live in the engine; their engine transcript starts with the engine's projection of the old
  history, which `without_projected_history` drops (up to and including `history_end_item_id`)
- Read-only imports (the engine refused the file) exist only here: `read_only_summary` builds their summary and
  `read_history` the pre-import items of every import, both from the original file through `lib.pi_session_files`
- Original files are only read; a file that is gone yields None, never an error
- Used by `backend.routes.threads`
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from psycopg import errors

from lib import engine, pi_session_files
from lib.pi_session_files import SessionSource, SessionTranscript

if TYPE_CHECKING:
    from collections.abc import Iterable

    from psycopg_pool import ConnectionPool

HISTORY_ITEM_PREFIX = "history:"
READ_ONLY_HARNESS = "pi"
# The model id of a file with no `model_change` entry
UNKNOWN_MODEL = ""
_COLUMNS = "thread_id, source, path, continuable, history_end_item_id, archived"


class DuplicateImport(ValueError):
    """The file or the thread is already recorded as an import."""


@dataclass(frozen=True)
class ImportedThread:
    """One import; `archived` is the read-only thread's own state (continuable threads archive in the engine)."""

    thread_id: str
    source: SessionSource
    path: Path
    continuable: bool
    history_end_item_id: str | None
    archived: bool = False

    @property
    def is_read_only(self) -> bool:
        return not self.continuable

    def imported_from(self) -> engine.ImportedFrom:
        return engine.ImportedFrom(source=self.source, path=str(self.path), continuable=self.continuable)


class ThreadImports:
    """The `imported_threads` record of every user; ownership stays with `lib.thread_owners`."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def record(self, imported: ImportedThread) -> None:
        """Store an import; raises `DuplicateImport` when its path or thread is already recorded."""
        try:
            with self._pool.connection() as connection:
                connection.execute(
                    f"INSERT INTO imported_threads ({_COLUMNS}) VALUES (%s, %s, %s, %s, %s, %s)",
                    (
                        imported.thread_id,
                        imported.source,
                        str(imported.path),
                        imported.continuable,
                        imported.history_end_item_id,
                        imported.archived,
                    ),
                )
        except errors.UniqueViolation as exc:
            raise DuplicateImport(f"{imported.path} or thread {imported.thread_id} is already imported") from exc

    def by_thread(self, thread_id: str) -> ImportedThread | None:
        return self._one("thread_id = %s", thread_id)

    def by_path(self, path: Path) -> ImportedThread | None:
        return self._one("path = %s", str(path))

    def by_threads(self, thread_ids: Iterable[str]) -> dict[str, ImportedThread]:
        with self._pool.connection() as connection:
            rows = connection.execute(
                f"SELECT {_COLUMNS} FROM imported_threads WHERE thread_id = ANY(%s)", (list(thread_ids),)
            ).fetchall()
        return {row[0]: _imported_thread(row) for row in rows}

    def set_archived(self, thread_id: str, archived: bool) -> None:
        """The archived state of a read-only import."""
        with self._pool.connection() as connection:
            connection.execute("UPDATE imported_threads SET archived = %s WHERE thread_id = %s", (archived, thread_id))

    def _one(self, condition: str, value: str) -> ImportedThread | None:
        with self._pool.connection() as connection:
            row = connection.execute(f"SELECT {_COLUMNS} FROM imported_threads WHERE {condition}", (value,)).fetchone()
        return None if row is None else _imported_thread(row)


def _imported_thread(row: tuple) -> ImportedThread:
    thread_id, source, path, continuable, history_end_item_id, archived = row
    return ImportedThread(thread_id, source, Path(path), continuable, history_end_item_id, archived)


def with_imported(summary: engine.ThreadSummary, imported: ImportedThread | None) -> engine.ThreadSummary:
    """The summary carrying where its thread was imported from, unchanged for a thread that was not imported."""
    if imported is None:
        return summary
    return summary.model_copy(update={"imported": imported.imported_from()})


def read_only_summary(imported: ImportedThread) -> engine.ThreadSummary | None:
    """A read-only import's summary from its original file; None when the file is gone or no session file."""
    header = pi_session_files.read_session_header(imported.path)
    if header is None:
        return None
    facts = pi_session_files.read_session_facts(imported.path)
    return engine.ThreadSummary(
        thread_id=imported.thread_id,
        title=facts.name or header.title,
        cwd=header.cwd,
        harness=READ_ONLY_HARNESS,
        model=engine.ModelRef(harness=READ_ONLY_HARNESS, model=facts.model or UNKNOWN_MODEL, thinking=facts.thinking),
        created_at=header.timestamp,
        updated_at=facts.updated_at or header.timestamp,
        status="idle",
        archived=imported.archived,
        pinned=False,
        imported=imported.imported_from(),
    )


def read_history(imported: ImportedThread) -> SessionTranscript | None:
    """The original file's items, ids prefixed so they never meet engine ids; None when the file is gone."""
    header = pi_session_files.read_session_header(imported.path)
    if header is None:
        return None
    transcript = pi_session_files.read_transcript(imported.path, header.session_id)
    items = [{**item, "itemId": f"{HISTORY_ITEM_PREFIX}{item['itemId']}"} for item in transcript.items]
    return SessionTranscript(items=items, is_complete=transcript.is_complete)


def without_projected_history(items: list[engine.Item], imported: ImportedThread | None) -> list[engine.Item]:
    """The engine items after the projected copy of the old history; all of them when no end is recorded or found."""
    history_end_item_id = None if imported is None else imported.history_end_item_id
    item_ids = [item.get("id") for item in items]
    if history_end_item_id is None or history_end_item_id not in item_ids:
        return items
    return items[item_ids.index(history_end_item_id) + 1 :]
