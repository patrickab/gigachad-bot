"""Factory agent sessions and terminal Pi sessions become engine threads: a background sweep imports each new one.

- By capability, never by engine (contract engine-choice): each sweep first reads the harness catalog
  (`engine.read_session_handling`, which also keeps the answer for the routes). Unreadable: the sweep does nothing
- Where no harness declares `importSessions` (the engine lists sessions on disk itself, the Pi engine) the sweep
  imports, resyncs and announces nothing: it adopts instead, in development and production. Every terminal session
  (`thread_imports.terminal_sessions`: a file in the live session root, never an engine-created thread's file) that
  `engine.list_sessions` answers, that no user owns and that was created at least `ADOPTION_GRACE_SECONDS` ago becomes
  the owner's thread (`ThreadOwners.adopt`), announced to the adopting worker's sockets. Engine-created threads are
  never adopted: development and production share one engine but not a database, so an unowned one may be the other
  instance's user's thread or a hidden factory import. t3's are files outside the terminal layout; the Pi engine's
  are nested like terminal sessions, so the record of created threads every backend of the host appends to
  (`lib.thread_owners.created_thread_ids`) names them; an unreadable record means nothing is adopted that round. A
  thread created before the record existed, or through a pi-host no backend drove, has no line and is adopted like a
  terminal session. The grace keeps adoption off a session a running create, fork or side question has yet to
  register (and record); such an engine never lists factory agents' sessions. The rest of this docstring is the
  import sweep, where the engine imports

- Consumes the agent-factory's state under `~/.pi/agent`: its registry (`factory/agents/*.jsonl`, one record per agent
  with role, caller and session) and the session files under `factory/` and renamed old `factory-old*/` folders
- Provides `start(pool, announce, is_import_enabled)`/`stop()` for the backend lifespan: `sweep(pool)` now and every
  `SWEEP_SECONDS`
- A session is imported once it has been quiet for `QUIET_SECONDS`, so a running agent's file is not frozen half-written
- Terminal Pi sessions (`TERMINAL_SESSION_ROOTS`, live `~/.pi/agent/sessions` only) are imported as threads lists
  show, per `thread_imports.importable_sessions`: a session that is already a thread (clicked, swept before, the
  engine's own file) is left out. Archived Pi and OMP sessions stay click-import rows
- Each factory import is registered and hidden in one transaction (`ThreadOwners.mark_factory_session`), so it never shows in a
  thread list. Session files the registry does not name get a role from their path
- All threads belong to the owner: the user whose `users.tailscale_login` is the configured owner login
  (`config.session_owner_login`), however many users exist. With no login configured or no row for it yet
  (`users` fills on a login's first request), the sweep imports and resyncs nothing and warns once per reason, again
  only after the owner resolved in between; it never creates a user or picks another one
- The backend runs the sweep always; it imports only with `is_import_enabled` (`config.is_session_sweep_enabled`,
  development, by run-backend.sh)
- The engine refuses a session whose working directory is gone, as every deleted factory worktree is: the sweep creates
  the missing directory for the import and removes it again
- One backend worker imports or adopts at a time (a Postgres advisory lock); a file that fails is retried on the next
  sweep
- Following (contract terminal-session-import): every worker, lock or not, announces each listed imported thread whose
  original file got new entries since its sweep last saw the file and is quiet for `QUIET_SECONDS`, through the
  `announce` callback the backend hands to `start` (its sockets are per process); nothing is written anywhere
  - The last entry time seen per file lives in this process; a file seen first is only noted, so changes made while
    the backend was down are not announced
- Resync (contract engine-resync), in the worker holding the lock only: each listed continuable Pi import whose quiet
  original's last entry time differs from the record's `synced_last_entry` (persisted, so restarts lose nothing and
  call nothing anew) and whose engine thread is idle gets `thread_imports.resync_engine_copy`. A thread not idle or a
  failed call is retried next sweep; a conflict refusal is logged once and left until the file changes again. Only
  where some harness declares `resyncSessions`
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import contextlib
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
import json
import logging
from pathlib import Path
import shutil
import time
from typing import TYPE_CHECKING, Any
from uuid import UUID

from config import session_owner_login
from lib import engine, pi_session_files
from lib.thread_imports import (
    ImportedThread,
    ThreadImports,
    import_session_file,
    importable_sessions,
    last_entry_time,
    resync_engine_copy,
    terminal_sessions,
)
from lib.thread_owners import ThreadOwners, created_thread_ids

if TYPE_CHECKING:
    from collections.abc import Iterator

    from psycopg_pool import ConnectionPool

log = logging.getLogger(__name__)

SWEEP_SECONDS = 30
QUIET_SECONDS = 600
# A create, fork or side question registers its thread right after the engine made it; adoption waits this long.
ADOPTION_GRACE_SECONDS = 60
_AGENT_DIR = Path.home() / ".pi" / "agent"
_LOCK_KEY = "factory_sessions.sweep"

# Tells an owner's sockets that the thread's summary changed.
Announce = Callable[[UUID, str], None]
# Each imported thread's original file -> the last entry time this process's sweep saw in it.
_seen_last_entries: dict[Path, str | None] = {}
# Why the last sweep found no owner, once warned about; None while the owner resolves.
_warned_owner_problem: str | None = None
# Why the last adoption could not read the record of created threads, once warned about; None while it reads.
_warned_record_problem: str | None = None
# Why the last sweep could not read the harness catalog, once warned about; None while it reads.
_warned_catalog_problem: str | None = None


def terminal_session_roots(agent_dir: Path = _AGENT_DIR) -> tuple[Path, ...]:
    """The live terminal Pi sessions the sweep imports; archived Pi and OMP sessions stay click-import rows."""
    return (agent_dir / "sessions",)


TERMINAL_SESSION_ROOTS = terminal_session_roots()


def factory_roots(agent_dir: Path = _AGENT_DIR) -> list[Path]:
    """The factory's state folders, with renamed old ones (`factory-old-*`), whose sessions may predate the registry."""
    return [path for path in [agent_dir / "factory", *sorted(agent_dir.glob("factory-old*"))] if path.is_dir()]


def factory_sessions(agent_dir: Path = _AGENT_DIR) -> dict[Path, dict[str, Any]]:
    """Each existing factory session file with its latest registry record (role, caller)."""
    registry = agent_dir / "factory" / "agents"
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for registry_file in sorted(registry.glob("*.jsonl")):
        for line in registry_file.read_text(errors="replace").splitlines():
            try:
                record = json.loads(line)
                key = (record["session"]["dir"], record["session"]["id"])
            except (ValueError, KeyError, TypeError):
                continue
            if key not in latest or record.get("at", "") >= latest[key].get("at", ""):
                latest[key] = record
    found = {}
    for (directory, session_id), record in latest.items():
        if matches := sorted(Path(directory).glob(f"*_{session_id}.jsonl")):
            found[matches[-1]] = record
    for root in factory_roots(agent_dir):
        for path in sorted(root.rglob("*.jsonl")):
            if path not in found and registry not in path.parents and _is_session_file(path):
                found[path] = {"role": _role_from_path(path)}
    return found


def _is_session_file(path: Path) -> bool:
    try:
        with path.open(errors="replace") as handle:
            return json.loads(handle.readline()).get("type") == "session"
    except (OSError, ValueError, AttributeError):
        return False


def _role_from_path(path: Path) -> str:
    parts = path.parts
    if "scouts" in parts:
        return "scout"
    if any(part.endswith("reviews") for part in parts):
        return "reviewer"
    if "orchestrator" in parts:
        return "orchestrator"
    return ""


class _FactoryOwners(ThreadOwners):
    """Registers the imported thread hidden, as factory session *session_file*, in the same transaction."""

    def __init__(self, pool: ConnectionPool, user_id: UUID, session_file: Path, record: dict[str, Any]) -> None:
        super().__init__(pool, user_id)
        self._session_file = session_file
        self._record = record

    def register_import(self, thread_id: str) -> None:
        caller = self._record.get("caller") or {}
        role, kind, caller_id = self._record.get("role"), caller.get("kind"), caller.get("id")
        self.mark_factory_session(thread_id, str(self._session_file), role or "", kind or "", caller_id or "")


@contextmanager
def _existing_cwd(session_file: Path) -> Iterator[None]:
    header = pi_session_files.read_session_header(session_file)
    # Factory wave sessions run in a `<id>.cwd` symlink to their worktree, so a dead link means a missing target.
    cwd = Path(header.cwd).resolve() if header and header.cwd else None
    if cwd is None or cwd.exists():
        yield
        return
    first_created = next(path for path in [cwd, *cwd.parents] if path.parent.exists())
    cwd.mkdir(parents=True)
    try:
        yield
    finally:
        shutil.rmtree(first_created, ignore_errors=True)


def _owner(pool: ConnectionPool) -> UUID | None:
    """The user of the configured owner login; None, warned once per reason, while it does not resolve."""
    global _warned_owner_problem
    login = session_owner_login()
    if login is None:
        problem = "no owner login is configured (GIGACHAD_SESSION_OWNER_LOGIN)"
    else:
        with pool.connection() as connection:
            row = connection.execute("SELECT id FROM users WHERE tailscale_login = %s", (login,)).fetchone()
        if row is not None:
            _warned_owner_problem = None
            return row[0]
        problem = f"the owner login {login} has no user yet"
    if problem != _warned_owner_problem:
        log.warning("Session sweep skipped until the owner resolves: %s", problem)
        _warned_owner_problem = problem
    return None


def _todo(pool: ConnectionPool, agent_dir: Path) -> list[tuple[Path, dict[str, Any]]]:
    with pool.connection() as connection:
        done = {row[0] for row in connection.execute("SELECT session_file FROM thread_factory_sessions").fetchall()}
    quiet_since = time.time() - QUIET_SECONDS
    todo = []
    for path, record in factory_sessions(agent_dir).items():
        with contextlib.suppress(OSError):
            if str(path) not in done and (modified := path.stat().st_mtime) < quiet_since:
                todo.append((modified, path, record))
    return [(path, record) for _, path, record in sorted(todo, key=lambda item: item[0])]


def _quiet_terminal_sessions(pool: ConnectionPool, owner: UUID, agent_dir: Path) -> list[Path]:
    """The importable terminal session files quiet for `QUIET_SECONDS`, oldest first."""
    quiet_since = datetime.now(UTC) - timedelta(seconds=QUIET_SECONDS)
    roots = terminal_session_roots(agent_dir)
    importable = importable_sessions(roots, ThreadImports(pool), ThreadOwners(pool, owner))
    quiet = [listing for listing in importable if listing.updated_at < quiet_since]
    return [listing.path for listing in sorted(quiet, key=lambda listing: listing.updated_at)]


def _changed_imports(pool: ConnectionPool) -> list[tuple[UUID, str]]:
    """(owner, thread) of each listed import whose original file got new entries since last seen and is quiet now."""
    with pool.connection() as connection:
        rows = connection.execute(
            "SELECT owner.user_id, imported.thread_id, imported.path"
            " FROM imported_threads imported JOIN agent_threads owner USING (thread_id)"
        ).fetchall()
    quiet_since = time.time() - QUIET_SECONDS
    changed = []
    for user_id, thread_id, path_text in rows:
        path = Path(path_text)
        last_entry = last_entry_time(path)
        if path not in _seen_last_entries:
            _seen_last_entries[path] = last_entry
            continue
        if last_entry == _seen_last_entries[path] or not _is_quiet(path, quiet_since):
            continue
        _seen_last_entries[path] = last_entry
        if ThreadOwners(pool, user_id).is_listed(thread_id):
            changed.append((user_id, thread_id))
    return changed


def _is_quiet(path: Path, quiet_since: float) -> bool:
    try:
        return path.stat().st_mtime < quiet_since
    except OSError:
        return False


def _due_resyncs(pool: ConnectionPool) -> list[ImportedThread]:
    """Each listed continuable Pi import whose original file is quiet and has entries its engine copy may lack."""
    with pool.connection() as connection:
        rows = connection.execute(
            "SELECT owner.user_id, imported.thread_id"
            " FROM imported_threads imported JOIN agent_threads owner USING (thread_id)"
            " WHERE imported.continuable AND imported.source = 'pi'"
        ).fetchall()
    listed = [thread_id for user_id, thread_id in rows if ThreadOwners(pool, user_id).is_listed(thread_id)]
    quiet_since = time.time() - QUIET_SECONDS
    recorded = ThreadImports(pool).by_threads(listed).values()
    return [imported for imported in recorded if _is_resync_due(imported, quiet_since)]


def _is_resync_due(imported: ImportedThread, quiet_since: float) -> bool:
    last_entry = last_entry_time(imported.path)
    has_unsynced_entries = last_entry is not None and last_entry != imported.synced_last_entry
    return has_unsynced_entries and _is_quiet(imported.path, quiet_since)


async def _resync_imports(pool: ConnectionPool) -> None:
    """Brings each due import's engine copy up to its original file (`_due_resyncs`); an engine thread not idle waits."""
    imports = ThreadImports(pool)
    for imported in await asyncio.to_thread(_due_resyncs, pool):
        try:
            thread = await engine.get_thread(imported.thread_id)
            if thread.status == "idle":
                await resync_engine_copy(imported, imports)
        except Exception as exc:  # noqa: BLE001 - one bad thread must not stop the others; retried next sweep
            is_conflict = isinstance(exc, engine.EngineRejected) and exc.code == "conflict"
            if is_conflict:
                log.warning("Imported thread %s keeps its engine copy of %s: %s", imported.thread_id, imported.path, exc)
            else:
                log.warning("Imported thread %s did not resync: %s: %s", imported.thread_id, type(exc).__name__, exc)


async def sweep(
    pool: ConnectionPool, agent_dir: Path = _AGENT_DIR, announce: Announce | None = None, *, is_import_enabled: bool = True
) -> int:
    """Imports every quiet factory and terminal session not imported yet, oldest first; the number imported.

    - Reads the harness catalog first; unreadable: does nothing
    - An engine that does not import sessions: adopts instead (`_adopt_sessions`), the number adopted
    - Otherwise only with *is_import_enabled*: the worker holding the lock then resyncs due imports where the engine
      resyncs (`_resync_imports`); every worker hands each changed import (`_changed_imports`) to *announce*
    """
    handling = await _session_handling()
    if handling is None:
        return 0
    if not handling.imports_sessions:
        return await _run_locked(pool, lambda: _adopt_sessions(pool, agent_dir, announce))
    if not is_import_enabled:
        return 0
    imported = await _run_locked(pool, lambda: _sweep_locked(pool, agent_dir, handling.resyncs_sessions))
    if announce is not None:
        for user_id, thread_id in await asyncio.to_thread(_changed_imports, pool):
            announce(user_id, thread_id)
    return imported


async def _session_handling() -> engine.SessionHandling | None:
    """The catalog's session handling; None, warned once per reason, while it cannot be read."""
    global _warned_catalog_problem
    try:
        handling = await engine.read_session_handling()
    except (engine.EngineUnavailable, engine.EngineBadResponse, engine.EngineRejected) as exc:
        problem = f"{type(exc).__name__}: {exc}"
        if problem != _warned_catalog_problem:
            log.warning("Session sweep skipped until the harness catalog reads: %s", problem)
            _warned_catalog_problem = problem
        return None
    _warned_catalog_problem = None
    return handling


async def _run_locked(pool: ConnectionPool, run: Callable[[], Awaitable[int]]) -> int:
    """*run*'s count while this worker holds the sweep lock; 0 without running when another worker holds it."""
    with pool.connection() as connection:
        (locked,) = connection.execute("SELECT pg_try_advisory_lock(hashtext(%s))", (_LOCK_KEY,)).fetchone()
        if not locked:
            return 0
        try:
            return await run()
        finally:
            connection.execute("SELECT pg_advisory_unlock(hashtext(%s))", (_LOCK_KEY,))


async def _sweep_locked(pool: ConnectionPool, agent_dir: Path, is_resync_enabled: bool) -> int:
    owner = await asyncio.to_thread(_owner, pool)
    if owner is None:
        return 0
    imports = ThreadImports(pool)
    imported = 0
    for path, record in await asyncio.to_thread(_todo, pool, agent_dir):
        try:
            with _existing_cwd(path):
                await import_session_file(path, _FactoryOwners(pool, owner, path, record), imports, is_read_only_when_refused=True)
            imported += 1
        except Exception as exc:  # noqa: BLE001 - one bad file must not stop the others; retried next sweep
            log.warning("Factory session %s did not import: %s: %s", path, type(exc).__name__, exc)
    terminal_owners = ThreadOwners(pool, owner)
    for path in await asyncio.to_thread(_quiet_terminal_sessions, pool, owner, agent_dir):
        try:
            await import_session_file(path, terminal_owners, imports, is_read_only_when_refused=True)
            imported += 1
        except Exception as exc:  # noqa: BLE001 - one bad file must not stop the others; retried next sweep
            log.warning("Terminal session %s did not import: %s: %s", path, type(exc).__name__, exc)
    if is_resync_enabled:
        await _resync_imports(pool)
    return imported


def _created_thread_ids() -> set[str] | None:
    """The record of created threads; None, warned once per reason, while it cannot be read."""
    global _warned_record_problem
    try:
        created = created_thread_ids()
    except OSError as exc:
        problem = f"{type(exc).__name__}: {exc}"
        if problem != _warned_record_problem:
            log.warning("Adoption skipped until the record of created threads reads: %s", problem)
            _warned_record_problem = problem
        return None
    _warned_record_problem = None
    return created


async def _adopt_sessions(pool: ConnectionPool, agent_dir: Path, announce: Announce | None) -> int:
    """Makes every settled terminal session the engine lists and no user owns the owner's thread; the number adopted."""
    owner = await asyncio.to_thread(_owner, pool)
    if owner is None:
        return 0
    created = await asyncio.to_thread(_created_thread_ids)
    if created is None:
        return 0
    owners = ThreadOwners(pool, owner)
    sessions = await engine.list_sessions()
    listings = await asyncio.to_thread(terminal_sessions, terminal_session_roots(agent_dir))
    terminal_session_ids = {listing.header.session_id for listing in listings} - created
    registered = await asyncio.to_thread(owners.registered)
    created_before = datetime.now(UTC) - timedelta(seconds=ADOPTION_GRACE_SECONDS)
    adoptable = [
        session.thread_id
        for session in sessions
        if session.thread_id in terminal_session_ids
        and session.thread_id not in registered
        and datetime.fromisoformat(session.created_at) < created_before
    ]
    adopted = [thread_id for thread_id in adoptable if await asyncio.to_thread(owners.adopt, thread_id)]
    if announce is not None:
        for thread_id in adopted:
            announce(owner, thread_id)
    return len(adopted)


async def _sweep_forever(pool: ConnectionPool, announce: Announce, is_import_enabled: bool) -> None:
    while True:
        try:
            if count := await sweep(pool, announce=announce, is_import_enabled=is_import_enabled):
                log.info("Imported or adopted %d sessions", count)
        except Exception:
            log.exception("Factory session sweep failed")
        await asyncio.sleep(SWEEP_SECONDS)


_sweeper: asyncio.Task[None] | None = None


def start(pool: ConnectionPool, announce: Announce, is_import_enabled: bool) -> None:
    """Sweep now and every `SWEEP_SECONDS` in the background, for the backend's lifetime; *announce* tells owners."""
    global _sweeper
    sweeping = _sweep_forever(pool, announce, is_import_enabled)
    _sweeper = asyncio.create_task(sweeping, name="factory-session-sweep")


async def stop() -> None:
    global _sweeper
    if _sweeper:
        _sweeper.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await _sweeper
        _sweeper = None
