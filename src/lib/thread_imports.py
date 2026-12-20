"""Threads made from old Pi and OMP session files: the `imported_threads` record and what gigachad serves from it.

- Contract imported-threads. Only this module writes `imported_threads`; a record cascades away with the thread's
  ownership row (`lib.thread_owners`), so a thread is registered before it is recorded
- Continuable imports live in the engine; their engine transcript starts with the engine's projection of the old
  history, which `without_projected_history` drops (up to and including `history_end_item_id`)
- Read-only imports (the engine refused the file) exist only here: `read_only_summary` builds their summary and
  `read_history` the pre-import items of every import, both from the original file through `lib.pi_session_files`
- Original files are only read; a file that is gone yields None, never an error
- `import_session_file` is the one on-demand import (Pi tab and workbench): idempotent by path, serialised per file in
  this process; an OMP file goes to the engine as its Pi translation under
  `${XDG_STATE_HOME:-~/.local/state}/gigachad-bot/imports/omp/`, the record keeps the original path
- Used by `backend.routes.threads` and `backend.routes.workbench`
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import os
from pathlib import Path
from typing import TYPE_CHECKING

from psycopg import errors

from lib import engine, pi_session_files
from lib.async_utils import KeyedLocks
from lib.pi_session_files import SessionHeader, SessionSource, SessionTranscript

if TYPE_CHECKING:
    from collections.abc import Iterable

    from psycopg_pool import ConnectionPool

    from lib.thread_owners import ThreadOwners

HISTORY_ITEM_PREFIX = "history:"
READ_ONLY_ID_PREFIX = "pi-import:"
# Each file's import in this process, so concurrent opens share the thread the first one makes.
_importing: KeyedLocks[Path] = KeyedLocks()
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

    def native_session_id(self) -> str | None:
        """The original Pi/OMP session id (its file header's `id`, which old factory waves carry); None when the file
        is gone and the thread is continuable (a read-only thread's id holds it)."""
        if self.thread_id.startswith(READ_ONLY_ID_PREFIX):
            return self.thread_id.removeprefix(READ_ONLY_ID_PREFIX)
        header = pi_session_files.read_session_header(self.path)
        return None if header is None else header.session_id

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

    def recorded_paths(self) -> set[Path]:
        """The original file of every import, of every user."""
        with self._pool.connection() as connection:
            rows = connection.execute("SELECT path FROM imported_threads").fetchall()
        return {Path(row[0]) for row in rows}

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


async def import_session_file(
    session_file: Path, owners: ThreadOwners, imports: ThreadImports, *, is_read_only_when_refused: bool
) -> ImportedThread:
    """The import of the session file, made now when it has none; its thread is registered to the user first.

    - The engine refusing the file: with `is_read_only_when_refused` it becomes the read-only `pi-import:<sessionId>`
      thread, else `EngineRejected` escapes and nothing is recorded; `CapabilityUnsupported` always escapes
    - Raises `ThreadNotOwned` when another user's thread holds the file
    """
    async with _importing(session_file):
        recorded = await asyncio.to_thread(imports.by_path, session_file)
        if recorded is None:
            recorded = await _import(session_file, owners, imports, is_read_only_when_refused)
        await asyncio.to_thread(owners.require, recorded.thread_id)
        return recorded


async def _import(
    session_file: Path, owners: ThreadOwners, imports: ThreadImports, is_read_only_when_refused: bool
) -> ImportedThread:
    # A file whose header does not read goes to the engine as Pi: the engine decides whether it imports.
    header = await asyncio.to_thread(pi_session_files.read_session_header, session_file)
    try:
        imported = await _continuable_import(session_file, header, owners)
    except engine.EngineRejected as exc:
        is_kept_read_only = is_read_only_when_refused and not isinstance(exc, engine.CapabilityUnsupported)
        if not is_kept_read_only or header is None:
            raise
        imported = ImportedThread(
            thread_id=f"{READ_ONLY_ID_PREFIX}{header.session_id}",
            source=header.source,
            path=session_file,
            continuable=False,
            history_end_item_id=None,
            archived=pi_session_files.is_archived_session_file(session_file),
        )
        await asyncio.to_thread(owners.register, imported.thread_id)
    try:
        await asyncio.to_thread(imports.record, imported)
    except DuplicateImport:
        return await _first_recorded(imported, owners, imports)
    return imported


async def _continuable_import(session_file: Path, header: SessionHeader | None, owners: ThreadOwners) -> ImportedThread:
    """An engine thread from the file, registered to the user."""
    source: SessionSource = "pi" if header is None else header.source
    is_omp = source == "omp"
    pi_file = await asyncio.to_thread(_translated_omp_file, session_file) if is_omp else session_file
    thread = await engine.import_session(pi_file)
    await asyncio.to_thread(owners.register, thread.thread_id)
    projected_history = await engine.items(thread.thread_id)
    history_end_item_id = projected_history[-1].get("id") if projected_history else None
    return ImportedThread(
        thread_id=thread.thread_id,
        source=source,
        path=session_file,
        continuable=True,
        history_end_item_id=history_end_item_id if isinstance(history_end_item_id, str) else None,
    )


async def _first_recorded(imported: ImportedThread, owners: ThreadOwners, imports: ThreadImports) -> ImportedThread:
    """The import another worker recorded first for the same file (or read-only thread id).

    The engine may answer a second import of a file with the same thread; a different one of ours is dropped.
    """
    recorded = await asyncio.to_thread(imports.by_path, imported.path)
    recorded = recorded or await asyncio.to_thread(imports.by_thread, imported.thread_id)
    if recorded is None:
        raise DuplicateImport(f"{imported.path} was recorded and is gone again")
    is_own_thread_orphaned = imported.continuable and recorded.thread_id != imported.thread_id
    if is_own_thread_orphaned:
        await engine.delete_thread(imported.thread_id)
        await asyncio.to_thread(owners.forget, imported.thread_id)
    return recorded


def omp_translation_directory() -> Path:
    state_home = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(state_home) / "gigachad-bot" / "imports" / "omp"


def _translated_omp_file(session_file: Path) -> Path:
    """The OMP file's Pi translation, written anew beside earlier ones."""
    directory = omp_translation_directory()
    directory.mkdir(parents=True, exist_ok=True)
    translated = directory / session_file.name
    translated.write_text(pi_session_files.to_pi_format(session_file), encoding="utf-8")
    return translated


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
