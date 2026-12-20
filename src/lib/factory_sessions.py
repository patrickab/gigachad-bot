"""Factory agent sessions become engine threads, hidden from thread lists: a background sweep imports each new one.

- Consumes the agent-factory's state under `~/.pi/agent`: its registry (`factory/agents/*.jsonl`, one record per agent
  with role, caller and session) and the session files under `factory/` and renamed old `factory-old*/` folders
- Provides `start(pool)`/`stop()` for the backend lifespan: `sweep(pool)` now and every `SWEEP_SECONDS`
- A session is imported once it has been quiet for `QUIET_SECONDS`, so a running agent's file is not frozen half-written
- Each import is registered and hidden in one transaction (`ThreadOwners.mark_factory_session`), so it never shows in a
  thread list. Session files the registry does not name get a role from their path
- The threads belong to the user who owns the factory threads already imported; a database without any imports none
- The engine refuses a session whose working directory is gone, as every deleted factory worktree is: the sweep creates
  the missing directory for the import and removes it again
- One backend worker sweeps at a time (a Postgres advisory lock); a file that fails is retried on the next sweep
"""

from __future__ import annotations

import asyncio
import contextlib
from contextlib import contextmanager
import json
import logging
from pathlib import Path
import shutil
import time
from typing import TYPE_CHECKING, Any

from lib import pi_session_files
from lib.thread_imports import ThreadImports, import_session_file
from lib.thread_owners import ThreadOwners

if TYPE_CHECKING:
    from collections.abc import Iterator
    from uuid import UUID

    from psycopg_pool import ConnectionPool

log = logging.getLogger(__name__)

SWEEP_SECONDS = 300
QUIET_SECONDS = 600
_AGENT_DIR = Path.home() / ".pi" / "agent"
_LOCK_KEY = "factory_sessions.sweep"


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

    def register(self, thread_id: str) -> None:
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
    with pool.connection() as connection:
        row = connection.execute(
            "SELECT owner.user_id FROM thread_factory_sessions factory"
            " JOIN agent_threads owner USING (thread_id) ORDER BY factory.created_at DESC LIMIT 1"
        ).fetchone()
    return None if row is None else row[0]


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


async def sweep(pool: ConnectionPool, agent_dir: Path = _AGENT_DIR) -> int:
    """Imports every quiet factory session not imported yet, oldest first; the number imported."""
    with pool.connection() as connection:
        (locked,) = connection.execute("SELECT pg_try_advisory_lock(hashtext(%s))", (_LOCK_KEY,)).fetchone()
        if not locked:
            return 0
        try:
            return await _sweep_locked(pool, agent_dir)
        finally:
            connection.execute("SELECT pg_advisory_unlock(hashtext(%s))", (_LOCK_KEY,))


async def _sweep_locked(pool: ConnectionPool, agent_dir: Path) -> int:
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
    return imported


async def _sweep_forever(pool: ConnectionPool) -> None:
    while True:
        try:
            if count := await sweep(pool):
                log.info("Imported %d factory sessions", count)
        except Exception:
            log.exception("Factory session sweep failed")
        await asyncio.sleep(SWEEP_SECONDS)


_sweeper: asyncio.Task[None] | None = None


def start(pool: ConnectionPool) -> None:
    """Sweep now and every `SWEEP_SECONDS` in the background, for the backend's lifetime."""
    global _sweeper
    _sweeper = asyncio.create_task(_sweep_forever(pool), name="factory-session-sweep")


async def stop() -> None:
    global _sweeper
    if _sweeper:
        _sweeper.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await _sweeper
        _sweeper = None
