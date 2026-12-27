"""Terminal Pi sessions become the owner's threads: a background sweep adopts each settled one the engine knows.

- Adoption, in development and production: every terminal session (`thread_imports.terminal_sessions`: a file in the
  live session root, never an engine-created thread's file) that no user owns, that the engine knows under its file's
  id and that was created at least `ADOPTION_GRACE_SECONDS` ago becomes the owner's thread (`ThreadOwners.adopt`,
  which announces it to every worker)
- Never a session the engine calls hidden, as the factory creates its agents' (contract factory-agent-visibility). A
  process asks for a hidden one once, else every round would ask for every factory agent there ever was: one made
  listed later is adopted after the backend's next start
- Never a session `lib.threads.factory_agents_migration` names: it runs first in every round, also without an owner
- The files are looked at first and the engine is asked per session left to adopt, so a sweep with none, the usual
  one, makes no engine call. A session moved from the retired engine answers under its old thread id: never adopted
- Engine-created threads are never adopted: development and production share one engine but not a database, so an
  unowned one may be the other instance's user's thread. Files an earlier engine wrote flat into the session root fall
  outside the terminal layout; the Pi engine nests its threads like terminal sessions, so the record of created
  threads every backend of the host appends to (`lib.threads.thread_owners.created_thread_ids`) names them; an unreadable
  record means nothing is adopted that round. A thread created before the record existed, or through a genai-host no
  backend drove, has no line and is adopted like a terminal session
- The grace keeps adoption off a session a running create, fork or side question has yet to register (and record). It
  counts from the round's start, so a slow round never adopts a session recorded after it read the records
- Provides the background job `sweep_forever(pool)`: `sweep(pool)` now and every `SWEEP_SECONDS`
- All threads belong to the owner: the user whose `users.tailscale_login` is the configured owner login
  (`config.session_owner_login`), however many users exist. With no login configured or no row for it yet
  (`users` fills on a login's first request), the sweep adopts nothing and warns once per reason, again only after
  the owner resolved in between; it never creates a user or picks another one
- Every backend worker sweeps, also at the same time: `ThreadOwners.adopt` lets one of them win each thread, and only
  that one announces it
"""

from __future__ import annotations

import asyncio
import contextlib
from datetime import UTC, datetime, timedelta
import logging
from typing import TYPE_CHECKING

from config import pi_agent_dir, session_owner_login
from lib.foundation import background
from lib.threads import engine, factory_agents_migration
from lib.threads.thread_imports import terminal_sessions
from lib.threads.thread_owners import ThreadOwners, created_thread_ids

if TYPE_CHECKING:
    from pathlib import Path
    from uuid import UUID

    from psycopg_pool import ConnectionPool

log = logging.getLogger(__name__)

SWEEP_SECONDS = 30
# A create, fork or side question registers its thread right after the engine made it; adoption waits this long.
ADOPTION_GRACE_SECONDS = 60

# Why the last sweep found no owner, once warned about; None while the owner resolves.
_warned_owner_problem: str | None = None
# Why the last adoption could not read the record of created threads, once warned about; None while it reads.
_warned_record_problem: str | None = None
# The sessions the engine called hidden, never asked for again.
_hidden_ids: set[str] = set()


def terminal_session_roots() -> tuple[Path, ...]:
    """The live terminal Pi sessions the sweep adopts."""
    return (pi_agent_dir() / "sessions",)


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


def _created_ids() -> set[str] | None:
    """The threads a backend created; None, warned once per reason, while their record cannot be read."""
    global _warned_record_problem
    try:
        created_ids = created_thread_ids()
    except OSError as exc:
        problem = f"{type(exc).__name__}: {exc}"
        if problem != _warned_record_problem:
            log.warning("Adoption skipped until the record of created threads reads: %s", problem)
            _warned_record_problem = problem
        return None
    _warned_record_problem = None
    return created_ids


async def sweep(pool: ConnectionPool) -> int:
    """Makes every settled, listed terminal session the engine knows and no user owns the owner's thread; the number adopted."""
    created_before = datetime.now(UTC) - timedelta(seconds=ADOPTION_GRACE_SECONDS)
    factory_agent_ids = await factory_agents_migration.migrate()
    owner = await asyncio.to_thread(_owner, pool)
    if owner is None or factory_agent_ids is None:
        return 0
    created_ids = await asyncio.to_thread(_created_ids)
    if created_ids is None:
        return 0
    owners = ThreadOwners(pool, owner)
    listings = await asyncio.to_thread(terminal_sessions, terminal_session_roots())
    registered = await asyncio.to_thread(owners.registered)
    session_ids = {listing.header.session_id for listing in listings}
    sessions = await _listed_sessions(session_ids - created_ids - factory_agent_ids - registered - _hidden_ids)
    adoptable = [
        session.thread_id
        for session in sessions
        if datetime.fromisoformat(session.created_at) < created_before
    ]
    adopted = [thread_id for thread_id in adoptable if await asyncio.to_thread(owners.adopt, thread_id)]
    if adopted:
        log.info("Adopted %d sessions", len(adopted))
    return len(adopted)


async def _listed_sessions(session_ids: set[str]) -> list[engine.ThreadSummary]:
    """The sessions the engine serves under these very ids and does not call hidden, newest first."""
    sessions: list[engine.ThreadSummary] = []
    for session_id in session_ids:
        with contextlib.suppress(engine.ThreadNotFound):
            session = await engine.get_thread(session_id)
            is_served_under_its_own_id = session.thread_id == session_id
            if session.visibility == "hidden":
                _hidden_ids.add(session_id)
            elif is_served_under_its_own_id:
                sessions.append(session)
    return sorted(
        sessions,
        key=lambda session: (datetime.fromisoformat(session.updated_at), session.thread_id),
        reverse=True,
    )


async def sweep_forever(pool: ConnectionPool) -> None:
    await background.repeat(lambda: sweep(pool), SWEEP_SECONDS, "Session sweep failed")
