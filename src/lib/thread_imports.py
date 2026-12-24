"""Threads made from old Pi and OMP session files: the `imported_threads` record and what gigachad serves from it.

- Contract imported-threads. Nothing writes new imports any more; the existing records are read, and a read-only
  import's archived state is kept here. A record cascades away with the thread's ownership row (`lib.thread_owners`)
- A continuable import lives in the engine, whose transcript holds the whole session: `read_history` answers it no
  items and its summary does not follow the original file
- Read-only imports (the engine refused the file) exist only here: `read_only_summary` builds their summary and
  `read_history` their items, both from the original file through `lib.pi_session_files`
- `hidden_original_ids` names the originals lists leave out beside their import
- Original files are only read; a file that is gone yields None, never an error
- `terminal_sessions` lists the session files a user ran in a terminal, header lines only, for adoption (`lib.factory_sessions`)
- Used by `backend.routes.threads`, `backend.routes.workbench` and `lib.factory_sessions`
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from lib import engine, pi_session_files
from lib.pi_session_files import SessionSource, SessionTranscript

if TYPE_CHECKING:
    from collections.abc import Iterable

    from psycopg_pool import ConnectionPool

HISTORY_ITEM_PREFIX = "history:"
READ_ONLY_ID_PREFIX = "pi-import:"
READ_ONLY_HARNESS = "pi"
# The model id of a file with no `model_change` entry
UNKNOWN_MODEL = ""
_COLUMNS = "thread_id, source, path, continuable, history_end_item_id, archived, synced_last_entry"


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
    """The `imported_threads` record of every user; ownership stays with `lib.thread_owners`."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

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

    def _one(self, condition: str, value: str) -> ImportedThread | None:
        with self._pool.connection() as connection:
            row = connection.execute(f"SELECT {_COLUMNS} FROM imported_threads WHERE {condition}", (value,)).fetchone()
        return None if row is None else _imported_thread(row)


def _imported_thread(row: tuple) -> ImportedThread:
    thread_id, source, path, continuable, history_end_item_id, archived, synced_last_entry = row
    return ImportedThread(thread_id, source, Path(path), continuable, history_end_item_id, archived, synced_last_entry)


def terminal_sessions(roots: Iterable[Path]) -> list[pi_session_files.SessionListing]:
    """The session files under *roots* a user ran in a terminal, newest first: never the engine's own files."""
    roots = tuple(roots)
    return [listing for listing in pi_session_files.list_sessions(roots) if not pi_session_files.is_engine_file(listing, roots)]


def with_imported(summary: engine.ThreadSummary, imported: ImportedThread | None) -> engine.ThreadSummary:
    """The summary carrying where its thread was imported from, unchanged for a thread that was not imported."""
    if imported is None:
        return summary
    return summary.model_copy(update={"imported": imported.imported_from()})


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
    """The session ids of import originals lists leave out: their import shows them.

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
    """A read-only import's file items, ids prefixed so they never meet engine ids; None when the file is gone.

    A continuable import has none: its engine transcript holds the whole session.
    """
    if imported.continuable:
        return SessionTranscript(items=[], is_complete=True)
    header = pi_session_files.read_session_header(imported.path)
    if header is None:
        return None
    transcript = pi_session_files.read_transcript(imported.path, header.session_id)
    items = [{**item, "itemId": f"{HISTORY_ITEM_PREFIX}{item['itemId']}"} for item in transcript.items]
    return SessionTranscript(items=items, is_complete=transcript.is_complete)
