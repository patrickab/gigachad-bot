"""Pi's logins, the same on every host of the network: the newest login of a provider wins.

- Consumes Pi's `auth.json`, the table `login_changes`, the hosts of `lib.machines` and genai-host's login renewal;
  provides `newer_than` for `POST /api/machines/logins` and `start()`/`stop()` for the backend lifespan
- Hosts only ask, none sends by itself: a host names what it holds by digest, and only a newer login travels, in the answer.
  Workhorses are never asked and never answer. No login is stored in the database or logged
- Providers may replace the refresh token when a login is renewed, so two hosts renewing the same login could log each other
  out. One host renews early (`_RENEW_BEFORE`), the first address of those that answer; the others take its result over long
  before Pi would renew by itself (5 minutes before the end). A host that does not answer counts as off only after
  `_SILENT_LOOKS`: right after waking up, a host may hold a login the others replaced long ago
- A login removed from `auth.json` is removed everywhere. When all are gone at once the file was lost, not logged out of:
  the other hosts' logins come back, and one logged in here afterwards is new. An unreadable file (Pi writes it in place) is
  looked at again later
- Keys that run a command or read a variable (`!`, `$`) belong to one machine and are left alone
- Limit, from three hosts on: when the first address keeps such a key of its own, nobody renews that provider early and each
  other host renews through its own Pi
"""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Iterator  # noqa: TC003 - used by the context manager's annotation
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
import hashlib
import json
import logging
import math
from pathlib import Path
import time
from typing import TYPE_CHECKING, Annotated, Any, Literal

import httpx
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from config import pi_agent_dir
from lib import genai_host, machines
from lib.atomic_write import write_atomically

if TYPE_CHECKING:
    from psycopg import Connection
    from psycopg_pool import ConnectionPool

log = logging.getLogger(__name__)

PROVIDERS = ("anthropic", "mistral", "openrouter")
"""The logins the user chose to share."""

LOOK_SECONDS = 5
_HOSTS_SECONDS = 60
_TIMEOUT_SECONDS = 10
_RENEW_BEFORE = timedelta(hours=1)
_RENEW_RETRY_SECONDS = 300
_SILENT_LOOKS = 12
_SLEPT_SECONDS = 60
"""A longer pause between two looks means the machine slept."""
# Older than any change; a login found at the first look is dated by its end from here, so the longest valid one wins
_FIRST_LOOK = datetime(2000, 1, 1, tzinfo=UTC)
_LONGEST_VALIDITY = 10**14  # caps an end that means "never", so the date stays in the past
_LOOKED = ""
"""The row of `login_changes` that says this host had its first look."""
# Pi's lock on `auth.json` (proper-lockfile): a folder beside it, abandoned when its holder stopped touching it
_LOCK_STALE_SECONDS = 30


class _Login(BaseModel):
    # Errors must not quote a login
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


class OAuthLogin(_Login):
    type: Literal["oauth"]
    access: str = Field(min_length=1)
    refresh: str  # empty for OpenRouter's browser login, a key that never ends
    expires: int = Field(ge=0, le=2**53 - 1)  # milliseconds since 1970


class KeyLogin(_Login):
    type: Literal["api_key"]
    key: str = Field(min_length=1, pattern=r"^[^!$][^$]*$")


Login = Annotated[OAuthLogin | KeyLogin, Field(discriminator="type")]


class HeldLogin(BaseModel):
    """What a host holds of one provider: the digest of its login, None once removed, and when that changed."""

    digest: str | None
    changed_at: AwareDatetime
    # The host uses a key of its own (`!`, `$`) and wants no other
    keeps_own: bool = False


class NewerLogin(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    login: Login | None
    changed_at: AwareDatetime


_LOGIN: TypeAdapter[OAuthLogin | KeyLogin] = TypeAdapter(Login, config=ConfigDict(hide_input_in_errors=True))
_NEWER = TypeAdapter(dict[str, NewerLogin], config=ConfigDict(hide_input_in_errors=True))
_HELD = TypeAdapter(dict[str, HeldLogin])


class LoginsUnreadable(Exception):
    """`auth.json` holds no JSON object right now."""


def _auth_file() -> Path:
    return (pi_agent_dir() / "auth.json").resolve()


def _read_file() -> dict[str, Any]:
    """Every login in `auth.json`; empty without the file."""
    try:
        logins = json.loads(_auth_file().read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}
    except ValueError:
        logins = None
    if not isinstance(logins, dict):
        raise LoginsUnreadable("auth.json is not a JSON object")
    return logins


def _parsed(raw: object) -> OAuthLogin | KeyLogin | None:
    """The login when it can be shared, None when it belongs to this machine alone."""
    try:
        return _LOGIN.validate_python(raw)
    except ValidationError:
        return None


def _digest(login: OAuthLogin | KeyLogin | None) -> str | None:
    return None if login is None else hashlib.sha256(login.model_dump_json().encode()).hexdigest()


def _rank(held: HeldLogin) -> tuple[datetime, str]:
    """Orders two states of one login the same way on every host."""
    return held.changed_at, held.digest or ""


@contextmanager
def _file_lock() -> Iterator[None]:
    """Pi's own lock on `auth.json`, so no renewal of a running Pi is lost."""
    lock = Path(f"{_auth_file()}.lock")
    lock.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    deadline = time.monotonic() + 2 * _LOCK_STALE_SECONDS
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > _LOCK_STALE_SECONDS:
                    lock.rmdir()
                    continue
            except FileNotFoundError:
                continue
            if time.monotonic() > deadline:
                raise TimeoutError("auth.json stayed locked") from None
            time.sleep(0.05)
    try:
        yield
    finally:
        lock.rmdir()


def _lock_changes(connection: Connection) -> None:
    connection.execute("SELECT pg_advisory_xact_lock(hashtextextended('login_changes', 0))")


def _remember(connection: Connection, provider: str, held: HeldLogin) -> None:
    connection.execute(
        "INSERT INTO login_changes (provider, digest, changed_at) VALUES (%s, %s, %s)"
        " ON CONFLICT (provider) DO UPDATE SET digest = EXCLUDED.digest, changed_at = EXCLUDED.changed_at",
        (provider, held.digest, held.changed_at),
    )


def _look(connection: Connection, logins: dict[str, Any]) -> dict[str, HeldLogin]:
    """What this host holds of each shared provider, after dating what changed since the last look."""
    shared = {name: login for name in PROVIDERS if (login := _parsed(logins.get(name))) is not None}
    recorded = {
        provider: HeldLogin(digest=digest, changed_at=changed_at)
        for provider, digest, changed_at in connection.execute("SELECT provider, digest, changed_at FROM login_changes")
    }
    now = datetime.now(UTC)
    is_first_look = recorded.pop(_LOOKED, None) is None
    if is_first_look:
        _remember(connection, _LOOKED, HeldLogin(digest=None, changed_at=now))
    if not any(name in logins for name in PROVIDERS):
        # Lost with the file: forgotten, so the other hosts' logins come back. Those logged out of before stay so
        connection.execute("DELETE FROM login_changes WHERE digest IS NOT NULL")
        return {name: before for name, before in recorded.items() if before.digest is None}
    held: dict[str, HeldLogin] = {}
    for name in PROVIDERS:
        login, before = shared.get(name), recorded.get(name)
        if login is None and (name in logins or before is None):
            continue  # this machine's own kind of key, or never there
        digest = _digest(login)
        if before is not None and before.digest == digest:
            held[name] = before
            continue
        if before is not None:
            # Outranks what it replaced even when the host that dated that has a clock ahead of this one
            changed_at = max(now, before.changed_at + timedelta(microseconds=1))
        elif is_first_look:
            valid_until = login.expires if isinstance(login, OAuthLogin) else 0
            changed_at = _FIRST_LOOK + timedelta(microseconds=min(valid_until, _LONGEST_VALIDITY))
        else:
            changed_at = now
        held[name] = HeldLogin(digest=digest, changed_at=changed_at)
        _remember(connection, name, held[name])
    return held


def holdings(pool: ConnectionPool) -> dict[str, HeldLogin]:
    """What this host tells the others it holds, by digest."""
    with pool.connection() as connection, connection.transaction():
        _lock_changes(connection)
        logins = _read_file()
        held = _look(connection, logins)
    own_kind = HeldLogin(digest=None, changed_at=datetime.now(UTC), keeps_own=True)
    return held | {name: own_kind for name in PROVIDERS if name in logins and name not in held}


def newer_than(pool: ConnectionPool, theirs: dict[str, HeldLogin]) -> dict[str, NewerLogin]:
    """The logins this host has newer than the asking one."""
    with pool.connection() as connection, connection.transaction():
        _lock_changes(connection)
        logins = _read_file()
        held = _look(connection, logins)
    return {
        name: NewerLogin(login=_parsed(logins.get(name)), changed_at=own.changed_at)
        for name, own in held.items()
        if name not in theirs or (not theirs[name].keeps_own and _rank(own) > _rank(theirs[name]))
    }


def take_over(pool: ConnectionPool, incoming: dict[str, NewerLogin]) -> None:
    """Store another host's logins where they are newer than this host's."""
    with pool.connection() as connection, connection.transaction():
        _lock_changes(connection)
        with _file_lock():
            logins = _read_file()
            held = _look(connection, logins)
            before = dict(logins)
            taken: dict[str, HeldLogin] = {}
            for name, change in incoming.items():
                state = HeldLogin(digest=_digest(change.login), changed_at=change.changed_at)
                is_own_kind = name in logins and name not in held
                if name not in PROVIDERS or is_own_kind or (name in held and _rank(state) <= _rank(held[name])):
                    continue
                taken[name] = state
                if change.login is None:
                    logins.pop(name, None)
                else:
                    logins[name] = change.login.model_dump(mode="json")
            if logins != before:
                write_atomically(_auth_file(), json.dumps(logins, indent=2).encode(), mode=0o600)
        for name, state in taken.items():
            _remember(connection, name, state)


def _ending_soon() -> list[str]:
    """The shared logins that must be renewed now."""
    limit = (datetime.now(UTC) + _RENEW_BEFORE).timestamp() * 1000
    logins = _read_file()
    return [name for name in PROVIDERS if isinstance(login := _parsed(logins.get(name)), OAuthLogin) and login.expires < limit]


_last_failures: dict[str, str] = {}
"""The kind of error of each host or provider whose last attempt failed."""


def _note(subject: str, failure: str | None) -> None:
    """Log a failure once. Only its kind: an error's text could quote an answer."""
    if failure is not None and _last_failures.get(subject) != failure:
        log.warning("The logins: %s failed with %s", subject, failure)
    if failure is None:
        _last_failures.pop(subject, None)
    else:
        _last_failures[subject] = failure


async def _ask(client: httpx.AsyncClient, pool: ConnectionPool, address: str, held: dict[str, HeldLogin]) -> bool:
    """Take over what the host at *address* has newer; False when it did not answer."""
    try:
        answer = await client.post(
            f"https://{address}/api/machines/logins",
            content=_HELD.dump_json(held),
            headers={"Content-Type": "application/json"},
        )
        answer.raise_for_status()
        newer = _NEWER.validate_json(answer.content)
    except httpx.HTTPStatusError as error:
        _note(address, f"status {error.response.status_code}")
        return False
    except (httpx.HTTPError, ValidationError) as error:
        _note(address, type(error).__name__)
        return False
    _note(address, None)
    if newer:
        await asyncio.to_thread(take_over, pool, newer)
    return True


async def _renew(pool: ConnectionPool) -> bool:
    """Renew the logins that end soon; False when one could not be."""
    is_done = True
    for name in await asyncio.to_thread(_ending_soon):
        try:
            await genai_host.renew_login(name, _RENEW_BEFORE)
            _note(f"renewing {name}", None)
        except Exception as error:
            _note(f"renewing {name}", type(error).__name__)
            is_done = False
    await asyncio.to_thread(holdings, pool)
    return is_done


async def _sync_forever(pool: ConnectionPool) -> None:
    renew_at = 0.0
    own_address: str | None = None
    others: list[str] = []
    hosts_read_at = -math.inf
    silent_looks: Counter[str] = Counter()
    looked_at = time.time()  # unlike the monotonic clock it goes on while the machine sleeps
    async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as client:
        while True:
            try:
                if time.monotonic() - hosts_read_at >= _HOSTS_SECONDS:
                    own_address, others = await machines.host_addresses()
                    hosts_read_at = time.monotonic()
                # Also while the tailnet is down: a change is dated when it happens, not when the hosts meet again
                held = await asyncio.to_thread(holdings, pool)
                if own_address is not None and others:
                    if time.time() - looked_at > _SLEPT_SECONDS:
                        silent_looks.clear()
                    looked_at = time.time()
                    answers = await asyncio.gather(*(_ask(client, pool, address, held) for address in others))
                    answering = [address for address, is_answered in zip(others, answers, strict=True) if is_answered]
                    has_slept = time.time() - looked_at > _SLEPT_SECONDS  # in the middle of asking
                    silent_looks = Counter({address: silent_looks[address] + 1 for address in others if address not in answering})
                    is_level = not has_slept and all(looks >= _SILENT_LOOKS for looks in silent_looks.values())
                    is_first = own_address <= min(answering, default=own_address)
                    if is_level and is_first and time.monotonic() >= renew_at:
                        is_renewed = await _renew(pool)
                        renew_at = 0.0 if is_renewed else time.monotonic() + _RENEW_RETRY_SECONDS
            except LoginsUnreadable:
                pass  # Pi is writing the file
            except Exception as error:
                _note("the sync", type(error).__name__)
            else:
                _note("the sync", None)
            await asyncio.sleep(LOOK_SECONDS)


_tasks: list[asyncio.Task[None]] = []


def start(pool: ConnectionPool) -> None:
    """Keep the logins in step with the other hosts for the backend's lifetime. Production only: they are its peers."""
    _tasks.append(asyncio.create_task(_sync_forever(pool), name="login-sync"))


async def stop() -> None:
    for task in _tasks:
        task.cancel()
    await asyncio.gather(*_tasks, return_exceptions=True)
    _tasks.clear()
