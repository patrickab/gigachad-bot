"""Threads made from old Pi and OMP session files: the `imported_threads` record and what gigachad serves from it.

- Contract imported-threads. Only this module writes `imported_threads`; a record cascades away with the thread's
  ownership row (`lib.thread_owners`), so a thread is registered before it is recorded
- Continuable imports live in the engine; their engine transcript starts with the engine's projection of the old
  history, which `without_projected_history` drops (up to and including `history_end_item_id`)
- Read-only imports (the engine refused the file) exist only here: `read_only_summary` builds their summary and
  `read_history` the pre-import items of every import, both from the original file through `lib.pi_session_files`
- Original files are only read; a file that is gone yields None, never an error
- Following the terminal (contract terminal-session-import): a continuable import's summary takes the original file's
  last entry time when it is later than the engine's, so the thread moves up after terminal turns
- Resync (contract engine-resync): `synced_last_entry` is the original's last entry time the engine copy holds, set at
  import. `resync_engine_copy` (run by the sweep in `lib.factory_sessions`) appends the terminal turns to the engine
  copy, so continuing in the app resumes Pi with them; it then moves `history_end_item_id` to the engine's last item,
  since `read_history` shows those turns from the original already. A conflict refusal (running, or continued in the
  app) only advances the marker, so the thread is not retried until its file changes again
- `import_session_file` is the one on-demand import (Pi tab and workbench): idempotent by path, serialised per file in
  this process; a continuable import gets its thread's config record (`lib.thread_configs`, role `coding`, the
  imported model pinned) unless the thread has one; an OMP file goes to the engine as its Pi translation under
  `${XDG_STATE_HOME:-~/.local/state}/gigachad-bot/imports/omp/`, the record keeps the original path
- `importable_sessions` is the one never-both rule: the `/importable` list and the terminal-session sweep
  (`lib.factory_sessions`) both take the files it answers, so a session shows either as a file or as its thread
- Where the engine lists sessions itself (contract engine-choice, `engine.lists_sessions_itself`, the Pi engine): a
  continuable import's engine transcript is whole and the engine's alone, so `read_history` answers it no items and
  `without_projected_history` cuts nothing; its summary does not follow the original file; `hidden_original_ids` names
  the originals lists leave out beside their import. Read-only imports stay served from their file. Everywhere else
  (also while the catalog is unknown) all of it acts as before, and `importable_sessions` offers an adopted session's file
- Used by `backend.routes.threads`, `backend.routes.workbench` and `lib.factory_sessions`
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime
import os
from pathlib import Path
from typing import TYPE_CHECKING

from psycopg import errors

from lib import engine, pi_session_files
from lib.async_utils import KeyedLocks
from lib.pi_session_files import SessionHeader, SessionSource, SessionTranscript
from lib.thread_configs import Deviations, ThreadConfig, ThreadConfigs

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
_COLUMNS = "thread_id, source, path, continuable, history_end_item_id, archived, synced_last_entry"


class DuplicateImport(ValueError):
    """The file or the thread is already recorded as an import."""


@dataclass(frozen=True)
class ImportedThread:
    """One import; `archived` is the read-only thread's own state (continuable threads archive in the engine).

    `synced_last_entry` is the original file's last entry time the engine copy holds; None when not known.
    """

    thread_id: str
    source: SessionSource
    path: Path
    continuable: bool
    history_end_item_id: str | None
    archived: bool = False
    synced_last_entry: str | None = None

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
    """The `imported_threads` record of every user; ownership stays with `lib.thread_owners`.

    `configs` writes an imported thread's config record.
    """

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool
        self.configs = ThreadConfigs(pool)

    def record(self, imported: ImportedThread) -> None:
        """Store an import; raises `DuplicateImport` when its path or thread is already recorded."""
        try:
            with self._pool.connection() as connection:
                connection.execute(
                    f"INSERT INTO imported_threads ({_COLUMNS}) VALUES (%s, %s, %s, %s, %s, %s, %s)",
                    (
                        imported.thread_id,
                        imported.source,
                        str(imported.path),
                        imported.continuable,
                        imported.history_end_item_id,
                        imported.archived,
                        imported.synced_last_entry,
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

    def every_import(self) -> list[ImportedThread]:
        """Every import, of every user."""
        with self._pool.connection() as connection:
            rows = connection.execute(f"SELECT {_COLUMNS} FROM imported_threads").fetchall()
        return [_imported_thread(row) for row in rows]

    def recorded_paths(self) -> set[Path]:
        """The original file of every import, of every user."""
        with self._pool.connection() as connection:
            rows = connection.execute("SELECT path FROM imported_threads").fetchall()
        return {Path(row[0]) for row in rows}

    def set_archived(self, thread_id: str, archived: bool) -> None:
        """The archived state of a read-only import."""
        with self._pool.connection() as connection:
            connection.execute("UPDATE imported_threads SET archived = %s WHERE thread_id = %s", (archived, thread_id))

    def set_synced(self, thread_id: str, synced_last_entry: str | None, history_end_item_id: str | None) -> None:
        """How far the continuable import's engine copy follows its original, and where its projected history ends."""
        with self._pool.connection() as connection:
            connection.execute(
                "UPDATE imported_threads SET synced_last_entry = %s, history_end_item_id = %s WHERE thread_id = %s",
                (synced_last_entry, history_end_item_id, thread_id),
            )

    def _one(self, condition: str, value: str) -> ImportedThread | None:
        with self._pool.connection() as connection:
            row = connection.execute(f"SELECT {_COLUMNS} FROM imported_threads WHERE {condition}", (value,)).fetchone()
        return None if row is None else _imported_thread(row)


def _imported_thread(row: tuple) -> ImportedThread:
    thread_id, source, path, continuable, history_end_item_id, archived, synced_last_entry = row
    return ImportedThread(thread_id, source, Path(path), continuable, history_end_item_id, archived, synced_last_entry)


def importable_sessions(
    roots: Iterable[Path], imports: ThreadImports, owners: ThreadOwners
) -> list[pi_session_files.SessionListing]:
    """The session files under *roots* that are no thread yet, newest first: a session shows as its file or its thread.

    Left out: files an import records (their thread shows), files whose id is a thread's, and the engine's own files
    (`pi_session_files.is_engine_file`). An engine file outlives its thread and may belong to another backend's user,
    so neither the import record nor the owner list catches every one; importing one would copy a thread.
    Unless the engine lists sessions itself, an adopted session's id counts as no thread's: an engine that imports does
    not serve it, its file is a terminal session again.
    """
    roots = tuple(roots)
    recorded_paths = imports.recorded_paths()
    registered = owners.registered()
    thread_ids = registered if engine.lists_sessions_itself() else registered - owners.adopted()
    return [
        listing
        for listing in terminal_sessions(roots)
        if listing.path not in recorded_paths and listing.header.session_id not in thread_ids
    ]


def terminal_sessions(roots: Iterable[Path]) -> list[pi_session_files.SessionListing]:
    """The session files under *roots* a user ran in a terminal, newest first: never the engine's own files."""
    roots = tuple(roots)
    return [listing for listing in pi_session_files.list_sessions(roots) if not pi_session_files.is_engine_file(listing, roots)]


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
        imported = await _continuable_import(session_file, header, owners, imports.configs)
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
        await asyncio.to_thread(owners.register_import, imported.thread_id)
    try:
        await asyncio.to_thread(imports.record, imported)
    except DuplicateImport:
        return await _first_recorded(imported, owners, imports)
    return imported


async def _continuable_import(
    session_file: Path, header: SessionHeader | None, owners: ThreadOwners, configs: ThreadConfigs
) -> ImportedThread:
    """An engine thread from the file, registered to the user, with a config record unless it has one."""
    source: SessionSource = "pi" if header is None else header.source
    is_omp = source == "omp"
    pi_file = await asyncio.to_thread(_translated_omp_file, session_file) if is_omp else session_file
    # Read before the engine copies the file: an entry written meanwhile then reads as not synced yet.
    synced_last_entry = await asyncio.to_thread(last_entry_time, session_file)
    thread = await engine.import_session(pi_file)
    await asyncio.to_thread(owners.register_import, thread.thread_id)
    config = ThreadConfig(role=engine.IMPORT_ROLE, deviations=Deviations.of_model(thread.model))
    await asyncio.to_thread(configs.create, thread.thread_id, config)
    return ImportedThread(
        thread_id=thread.thread_id,
        source=source,
        path=session_file,
        continuable=True,
        history_end_item_id=await _last_item_id(thread.thread_id),
        synced_last_entry=synced_last_entry,
    )


async def _last_item_id(thread_id: str) -> str | None:
    items = await engine.items(thread_id)
    last_item_id = items[-1].get("id") if items else None
    return last_item_id if isinstance(last_item_id, str) else None


async def resync_engine_copy(imported: ImportedThread, imports: ThreadImports) -> int:
    """Append the original file's new entries to the continuable import's engine copy; the number appended.

    - Success records the file's last entry time as synced and, when entries were appended, the engine's last item as
      the history end
    - A `conflict` refusal (running, or continued in the app) records only the last entry time, then escapes
    """
    # Read before the call: an entry written meanwhile then reads as not synced yet.
    last_entry = await asyncio.to_thread(last_entry_time, imported.path)
    try:
        appended = await engine.resync_thread(imported.thread_id)
    except engine.EngineRejected as exc:
        if exc.code == "conflict":
            await asyncio.to_thread(imports.set_synced, imported.thread_id, last_entry, imported.history_end_item_id)
        raise
    history_end_item_id = await _last_item_id(imported.thread_id) if appended else imported.history_end_item_id
    await asyncio.to_thread(imports.set_synced, imported.thread_id, last_entry, history_end_item_id)
    return appended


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
    """The summary carrying where its thread was imported from, unchanged for a thread that was not imported.

    A continuable import's `updated_at` is the later of the engine's and its original file's last entry time.
    """
    if imported is None:
        return summary
    update: dict[str, object] = {"imported": imported.imported_from()}
    # Where the engine lists sessions itself a continued original is a thread of its own (`hidden_original_ids`).
    is_following_original = imported.continuable and not engine.lists_sessions_itself()
    original_updated_at = last_entry_time(imported.path) if is_following_original else None
    if original_updated_at is not None and _is_later(original_updated_at, summary.updated_at):
        update["updated_at"] = original_updated_at
    return summary.model_copy(update=update)


# Path -> its (size, mtime_ns) and last entry time: an original file is parsed again only after it changed.
_last_entry_times: dict[Path, tuple[tuple[int, int], str | None]] = {}


def last_entry_time(path: Path) -> str | None:
    """The original file's last entry timestamp; None when the file is gone or no entry has one."""
    try:
        stat = path.stat()
        stamp = (stat.st_size, stat.st_mtime_ns)
        cached = _last_entry_times.get(path)
        if cached is None or cached[0] != stamp:
            cached = _last_entry_times[path] = (stamp, pi_session_files.read_session_facts(path).updated_at)
    except OSError:
        return None
    return cached[1]


def _is_later(file_timestamp: str, engine_timestamp: str) -> bool:
    """Whether the file's timestamp is after the engine's; a file timestamp that does not parse never is."""
    try:
        file_time = _aware(datetime.fromisoformat(file_timestamp))
    except ValueError:
        return False
    return file_time > _aware(datetime.fromisoformat(engine_timestamp))


def _aware(moment: datetime) -> datetime:
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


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


def hidden_original_ids(imports: ThreadImports) -> set[str]:
    """The session ids of import originals lists leave out where the engine lists sessions itself: their import shows them.

    Kept listed: a continuable import's original that got entries after the import's last sync (continued in a
    terminal). An import whose last sync is not known counts as synced.
    """
    hidden: set[str] = set()
    for imported in imports.every_import():
        if _is_continued_since_sync(imported):
            continue
        session_id = imported.native_session_id()
        if session_id is not None:
            hidden.add(session_id)
    return hidden


def _is_continued_since_sync(imported: ImportedThread) -> bool:
    if not imported.continuable or imported.synced_last_entry is None:
        return False
    last_entry = last_entry_time(imported.path)
    return last_entry is not None and last_entry != imported.synced_last_entry


def read_history(imported: ImportedThread) -> SessionTranscript | None:
    """The original file's items, ids prefixed so they never meet engine ids; None when the file is gone.

    A continuable import has none where the engine lists sessions itself: its engine transcript holds the whole session.
    """
    if imported.continuable and engine.lists_sessions_itself():
        return SessionTranscript(items=[], is_complete=True)
    header = pi_session_files.read_session_header(imported.path)
    if header is None:
        return None
    transcript = pi_session_files.read_transcript(imported.path, header.session_id)
    items = [{**item, "itemId": f"{HISTORY_ITEM_PREFIX}{item['itemId']}"} for item in transcript.items]
    return SessionTranscript(items=items, is_complete=transcript.is_complete)


def without_projected_history(items: list[engine.Item], imported: ImportedThread | None) -> list[engine.Item]:
    """The engine items after the projected copy of the old history; all of them where the engine lists
    sessions itself or when no end is recorded or found."""
    is_cut = imported is not None and not engine.lists_sessions_itself()
    history_end_item_id = imported.history_end_item_id if is_cut else None
    item_ids = [item.get("id") for item in items]
    if history_end_item_id is None or history_end_item_id not in item_ids:
        return items
    return items[item_ids.index(history_end_item_id) + 1 :]
