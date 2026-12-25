"""Threads made from old Pi and OMP session files: the `imported_threads` record and what gigachad serves from it.

- Contract imported-threads. Nothing writes new imports any more; the existing records are read, and a read-only
  import's archived state is kept here, each write of it announced to every worker (`lib.thread_owners.announce_change`).
  A record cascades away with the thread's ownership row (`lib.thread_owners`)
- A continuable import lives in the engine, whose transcript holds the whole session: `read_history` answers it no
  items and its summary does not follow the original file
- Read-only imports (the engine refused the file) exist only here: `read_only_summary` builds their summary and
  `read_history` their items, both from the original file through `lib.pi_session_files`
- `hidden_original_ids` names the originals lists leave out beside their import. Every recorded path ends in
  `_<session id>.jsonl`, so the database picks the imports of the listed originals and no other file is opened
- Original files are only read, and read again only after they changed; a file that is gone yields None, never an error
- Lists need only an original's last entry time, read from the end of the file; a read-only summary parses it whole
- `terminal_sessions` lists the session files a user ran in a terminal, header lines only, for adoption (`lib.factory_sessions`)
- Used by `backend.routes.threads`, `backend.routes.workbench` and `lib.factory_sessions`
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from lib import engine, pi_session_files
from lib.pi_session_files import SessionFacts, SessionHeader, SessionSource, SessionTranscript
from lib.thread_owners import announce_change

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from psycopg_pool import ConnectionPool

HISTORY_ITEM_PREFIX = "history:"
READ_ONLY_HARNESS = "pi"
# The model id of a file with no `model_change` entry
UNKNOWN_MODEL = ""
# Above the number of recorded imports, which no longer grows
_CACHED_ORIGINALS = 4096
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

    def of_originals(self, session_ids: Iterable[str]) -> list[tuple[str, ImportedThread]]:
        """Every import, of every user, whose original is one of *session_ids*, each with that id."""
        with self._pool.connection() as connection:
            rows = connection.execute(
                f"SELECT session_id, {_COLUMNS} FROM imported_threads"
                " JOIN unnest(%s::text[]) AS original(session_id) ON split_part(path, '_', -1) = session_id || '.jsonl'",
                (list(session_ids),),
            ).fetchall()
        return [(session_id, _imported_thread(columns)) for session_id, *columns in rows]

    def recorded_paths(self) -> set[Path]:
        """The original file of every import, of every user."""
        with self._pool.connection() as connection:
            rows = connection.execute("SELECT path FROM imported_threads").fetchall()
        return {Path(row[0]) for row in rows}

    def set_archived(self, thread_id: str, archived: bool) -> None:
        """The archived state of a read-only import."""
        with self._pool.connection() as connection, connection.transaction():
            connection.execute("UPDATE imported_threads SET archived = %s WHERE thread_id = %s", (archived, thread_id))
            announce_change(connection, thread_id)

    def _one(self, condition: str, value: str) -> ImportedThread | None:
        with self._pool.connection() as connection:
            row = connection.execute(f"SELECT {_COLUMNS} FROM imported_threads WHERE {condition}", (value,)).fetchone()
        return None if row is None else _imported_thread(row)


def _imported_thread(row: Sequence) -> ImportedThread:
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


@dataclass(frozen=True)
class _OriginalVersion:
    """An original file at one size and modification time: what was read from it holds until these change."""

    path: Path
    size_bytes: int
    modified_ns: int


def _current_version(path: Path) -> _OriginalVersion:
    stat = path.stat()
    return _OriginalVersion(path, stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=_CACHED_ORIGINALS)
def _last_entry_time(original: _OriginalVersion) -> str | None:
    return pi_session_files.read_last_entry_time(original.path)


@lru_cache(maxsize=_CACHED_ORIGINALS)
def _header_and_facts(original: _OriginalVersion) -> tuple[SessionHeader | None, SessionFacts]:
    """The original parsed whole; the header is None when it is no session file."""
    return pi_session_files.read_session_header(original.path), pi_session_files.read_session_facts(original.path)


def last_entry_time(path: Path) -> str | None:
    """The original file's last entry timestamp; None when the file is gone or no entry has one."""
    try:
        return _last_entry_time(_current_version(path))
    except OSError:
        return None


def read_only_summary(imported: ImportedThread) -> engine.ThreadSummary | None:
    """A read-only import's summary from its original file; None when the file is gone or no session file."""
    try:
        header, facts = _header_and_facts(_current_version(imported.path))
    except OSError:
        return None
    if header is None:
        return None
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


def hidden_original_ids(imports: ThreadImports, listed_ids: Iterable[str]) -> set[str]:
    """The import originals among *listed_ids* that lists leave out: their import shows them.

    Kept listed: a continuable import's original that is gone or got entries after the import's last sync (continued
    in a terminal). An import whose last sync is not known counts as synced.
    """
    return {session_id for session_id, imported in imports.of_originals(listed_ids) if _hides_original(imported)}


def _hides_original(imported: ImportedThread) -> bool:
    if imported.is_read_only:
        return True
    return imported.path.exists() and not _is_continued_since_sync(imported)


def _is_continued_since_sync(imported: ImportedThread) -> bool:
    if imported.synced_last_entry is None:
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
