"""Adopts the Pi sessions the owner ran in a terminal: a background sweep makes them threads of the configured owner.

Hidden sessions, as those of factory agents, and threads that any backend of this host created are left alone. While the
owner's login has no user, nothing is adopted.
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
# A new thread is registered only after the engine created it: until then it looks like a terminal session.
ADOPTION_GRACE_SECONDS = 60

# What was warned about last; None once it is solved.
_warned_owner_problem: str | None = None
_warned_record_problem: str | None = None
# Asked for once, else every round would ask the engine for every factory agent there ever was.
_hidden_ids: set[str] = set()


def terminal_session_roots() -> tuple[Path, ...]:
    return (pi_agent_dir() / "sessions",)


def _owner(pool: ConnectionPool) -> UUID | None:
    """The user of the configured owner login; None, with one warning per reason, while there is none."""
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
    """The threads a backend of this host created; None, with one warning per reason, while they cannot be read."""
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
    """Make every terminal session that no user owns and the engine does not hide a thread of the owner; the number adopted."""
    # From the start of the round: a slow one must not adopt a session registered after it read the records.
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
    """The sessions the engine knows under these very ids and does not hide, newest first."""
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
