"""Pi's logins, the same on every host of the network: the newest login of a provider wins.

- Consumes Pi's `auth.json`, the table `login_changes`, the hosts of `lib.machine_sync.machines` and genai-host's login renewal;
  provides `newer_than` for `POST /api/machines/logins`, the background job `sync_forever`,
  `signing_out` for `POST /api/logins/sign-out`, and the reading and writing of
  `auth.json` for `lib.machine_sync.claude_accounts`, whose parked logins are shared but never renewed
- Claude logins travel and are merged as one unit (`_merged_claude`): the latest switch decides which account is active, and
  of one account the login that ends last wins, wherever each host keeps it. So a host that was away loses nothing it renewed
- For that the account of the active login is recorded while Anthropic still accepts the login: an ended one has no name
- A switch made by another instance on the same `auth.json` (development, a preview) is recognized by its trace: a parked
  login is gone and the active one changed between two looks
- Hosts only ask, none sends by itself: a host names what it holds by digest, and only a newer login travels, in the answer.
  Workhorses are never asked and never answer. No login is stored in the database or logged
- Providers may replace the refresh token when a login is renewed, so two hosts renewing the same login could log each other
  out. One host renews early (`_RENEW_BEFORE`), the first address of those that answer; the others take its result over long
  before Pi would renew by itself (5 minutes before the end). A host that does not answer counts as off only after
  `_SILENT_LOOKS`: right after waking up, a host may hold a login the others replaced long ago
- A login removed from `auth.json` is removed everywhere. When all are gone at once the file was lost, not logged out of:
  the other hosts' logins come back, and one logged in here afterwards is new. An unreadable file (Pi writes it in place) is
  looked at again later
- So a sign-out through gigachad is recorded as it happens (`signing_out`): it also holds for the last login. One of
  the Claude login Pi uses counts as a switch and names its account, so a host that still has that login drops it
  instead of parking it
- Keys that run a command or read a variable (`!`, `$`) belong to one machine and are left alone
- Limit, from three hosts on: when the first address keeps such a key of its own, nobody renews that provider early and each
  other host renews through its own Pi
"""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Iterator  # noqa: TC003 - used by the context manager's annotation
from contextlib import contextmanager, suppress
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
from lib.foundation import background
from lib.foundation.atomic_write import write_atomically
from lib.foundation.upstream import tls_context
from lib.machine_sync import machines
from lib.model_access import genai_host

if TYPE_CHECKING:
    from psycopg import Connection
    from psycopg_pool import ConnectionPool

log = logging.getLogger(__name__)

PROVIDERS = ("anthropic", "mistral", "openrouter")
"""The logins the user chose to share."""
CLAUDE = "anthropic"
PARKED_PREFIX = f"{CLAUDE}@"
"""Before the name of a Claude account Pi does not use now (`lib.machine_sync.claude_accounts`)."""
UNNAMED = "Unnamed sign-in"
"""Starts the name of a Claude login Anthropic does not accept as it is, so it cannot say whose it is."""
_PROFILE_URL = "https://api.anthropic.com/api/oauth/profile"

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
_CLAUDE_RETRY_SECONDS = 60
"""The pause after Anthropic could not name a Claude login."""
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
    chosen_at: AwareDatetime | None = None
    # Whose login it is, for the Claude login Pi uses; None while Anthropic has not said
    account: str | None = None
    # The host uses a key of its own (`!`, `$`) and wants no other
    keeps_own: bool = False


class NewerLogin(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    login: Login | None
    changed_at: AwareDatetime
    chosen_at: AwareDatetime | None = None
    account: str | None = None


_LOGIN: TypeAdapter[OAuthLogin | KeyLogin] = TypeAdapter(Login, config=ConfigDict(hide_input_in_errors=True))
_NEWER = TypeAdapter(dict[str, NewerLogin], config=ConfigDict(hide_input_in_errors=True))
_HELD = TypeAdapter(dict[str, HeldLogin])


class LoginsUnreadable(Exception):
    """`auth.json` holds no JSON object right now."""


class ProfileUnavailable(Exception):
    """Anthropic did not say whose login this is."""


_account_names: dict[str, str] = {}
"""The name behind each Claude access token seen, by digest."""


def account_name(login: OAuthLogin) -> str:
    """Whose Claude login this is: the email, with the organization where that is not the personal one."""
    digest = hashlib.sha256(login.access.encode()).hexdigest()
    if digest in _account_names:
        return _account_names[digest]
    headers = {"Authorization": f"Bearer {login.access}", "anthropic-beta": "oauth-2025-04-20"}
    try:
        response = httpx.get(_PROFILE_URL, headers=headers, timeout=_TIMEOUT_SECONDS, verify=tls_context())
        if response.status_code in (401, 403):
            # Ended, or only expired: a name of its own, so it never replaces another one
            return f"{UNNAMED} {digest[:6]}"
        response.raise_for_status()
        profile = response.json()
        email, organization = profile["account"]["email"], profile["organization"]["name"]
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
        raise ProfileUnavailable("Anthropic did not say which account is signed in") from error
    name = email if organization == f"{email}'s Organization" else f"{email} ({organization})"
    _account_names[digest] = name
    return name


def _auth_file() -> Path:
    return (pi_agent_dir() / "auth.json").resolve()


def read_logins() -> dict[str, Any]:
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


def shared_login(raw: object) -> OAuthLogin | KeyLogin | None:
    """The login when it can be shared, None when it belongs to this machine alone."""
    try:
        return _LOGIN.validate_python(raw)
    except ValidationError:
        return None


def _digest(login: OAuthLogin | KeyLogin | None) -> str | None:
    return None if login is None else hashlib.sha256(login.model_dump_json().encode()).hexdigest()


def _rank(held: HeldLogin) -> tuple[datetime, datetime, str]:
    """Orders two states of one login the same way on every host."""
    return held.chosen_at or _FIRST_LOOK, held.changed_at, held.digest or ""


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


@contextmanager
def edited_logins() -> Iterator[dict[str, Any]]:
    """Every login in `auth.json` to change in place, written back when the block ends without an error."""
    with _file_lock():
        logins = read_logins()
        before = dict(logins)
        yield logins
        if logins != before:
            write_atomically(_auth_file(), json.dumps(logins, indent=2).encode(), mode=0o600)


@contextmanager
def unchanging_logins(pool: ConnectionPool) -> Iterator[Connection]:
    """Neither ask nor answer the other hosts during the block, so they get only what it ends with."""
    with pool.connection() as connection, connection.transaction():
        _lock_changes(connection)
        yield connection


@contextmanager
def signing_out(pool: ConnectionPool, provider: str) -> Iterator[None]:
    """Record the removal of *provider*'s login by the block as the owner's sign-out, not as part of a lost file."""
    with unchanging_logins(pool) as connection:
        with edited_logins() as logins:
            held = _look(connection, logins).get(provider)
            login = shared_login(logins.get(provider))
        # Asked before the sign-out: it may end the login, and then Anthropic no longer says
        account = _known_account(connection, login) if provider == CLAUDE and isinstance(login, OAuthLogin) else None
        yield
        with edited_logins() as logins:
            is_removed = provider not in logins
        if held is None or held.digest is None or not is_removed:
            return
        now = datetime.now(UTC)
        # Without the account's name no host could tell the signed-out login from one to park
        chosen_at = held.chosen_at if account is None else _after(held.chosen_at, now)
        removal = HeldLogin(digest=None, changed_at=_after(held.changed_at, now), chosen_at=chosen_at, account=account)
        _remember(connection, provider, removal)


def _known_account(connection: Connection, login: OAuthLogin) -> str | None:
    """`recorded_account`, None when nobody can say."""
    try:
        account = recorded_account(connection, login)
    except ProfileUnavailable:
        return None
    return None if account.startswith(UNNAMED) else account


def recorded_account(connection: Connection, login: OAuthLogin) -> str:
    """Whose login Pi's is, also once it ended; asks Anthropic when that was never recorded."""
    row = connection.execute(
        "SELECT account FROM login_changes WHERE provider = %s AND digest = %s AND account IS NOT NULL", (CLAUDE, _digest(login))
    ).fetchone()
    return row[0] if row is not None else account_name(login)


def date_changes(connection: Connection) -> None:
    """Date what this host changed right away, within `unchanging_logins`."""
    _look(connection, read_logins())


def mark_chosen(connection: Connection, account: str) -> bool:
    """Date the login of *account*, which Pi uses now, as the owner's choice; False when Pi has none any more.

    Within `unchanging_logins`.
    """
    with edited_logins() as logins:
        login = _look(connection, logins).get(CLAUDE)
    if login is None or login.digest is None:
        return False
    chosen_at = _after(login.chosen_at, datetime.now(UTC))
    _remember(connection, CLAUDE, login.model_copy(update={"chosen_at": chosen_at, "account": account}))
    return True


def _after(before: datetime | None, now: datetime) -> datetime:
    """*now*, or just after *before* when the host that dated that has a clock ahead of this one."""
    return now if before is None else max(now, before + timedelta(microseconds=1))


def _is_shared(name: str) -> bool:
    return name in PROVIDERS or name.startswith(PARKED_PREFIX)


def _is_claude(name: str) -> bool:
    return name == CLAUDE or name.startswith(PARKED_PREFIX)


def _lock_changes(connection: Connection) -> None:
    connection.execute("SELECT pg_advisory_xact_lock(hashtextextended('login_changes', 0))")


def _remember(connection: Connection, provider: str, held: HeldLogin) -> None:
    connection.execute(
        "INSERT INTO login_changes (provider, digest, changed_at, chosen_at, account) VALUES (%s, %s, %s, %s, %s)"
        " ON CONFLICT (provider) DO UPDATE SET digest = EXCLUDED.digest, changed_at = EXCLUDED.changed_at,"
        " chosen_at = EXCLUDED.chosen_at, account = EXCLUDED.account",
        (provider, held.digest, held.changed_at, held.chosen_at, held.account),
    )


def _look(connection: Connection, logins: dict[str, Any]) -> dict[str, HeldLogin]:
    """What this host holds of each shared provider, after dating what changed since the last look."""
    shared = {name: login for name, raw in logins.items() if _is_shared(name) and (login := shared_login(raw)) is not None}
    recorded = {
        provider: HeldLogin(digest=digest, changed_at=changed_at, chosen_at=chosen_at, account=account)
        for provider, digest, changed_at, chosen_at, account in connection.execute(
            "SELECT provider, digest, changed_at, chosen_at, account FROM login_changes"
        )
    }
    now = datetime.now(UTC)
    is_first_look = recorded.pop(_LOOKED, None) is None
    if is_first_look:
        _remember(connection, _LOOKED, HeldLogin(digest=None, changed_at=now))
    if not any(_is_shared(name) for name in logins):
        # Lost with the file: forgotten, so the other hosts' logins come back. Those logged out of before stay so
        connection.execute("DELETE FROM login_changes WHERE digest IS NOT NULL")
        return {name: before for name, before in recorded.items() if before.digest is None}
    unparked = {
        before.digest: name.removeprefix(PARKED_PREFIX)
        for name, before in recorded.items()
        if name.startswith(PARKED_PREFIX) and before.digest is not None and name not in logins
    }
    held: dict[str, HeldLogin] = {}
    for name in sorted({*shared, *recorded, *PROVIDERS}):
        login, before = shared.get(name), recorded.get(name)
        if login is None and (name in logins or before is None):
            continue  # this machine's own kind of key, or never there
        digest = _digest(login)
        if before is not None and before.digest == digest:
            held[name] = before
            continue
        if before is not None:
            changed_at = _after(before.changed_at, now)
        elif is_first_look:
            valid_until = login.expires if isinstance(login, OAuthLogin) else 0
            changed_at = _FIRST_LOOK + timedelta(microseconds=min(valid_until, _LONGEST_VALIDITY))
        else:
            changed_at = now
        chosen_at = before.chosen_at if before is not None else None
        # A switch by another instance, or a sign-in where no login was known, as after the file was lost
        if name == CLAUDE and login is not None and (unparked or (before is None and not is_first_look)):
            chosen_at = _after(chosen_at, now)
        account = unparked.get(digest) if name == CLAUDE else None
        held[name] = HeldLogin(digest=digest, changed_at=changed_at, chosen_at=chosen_at, account=account)
        _remember(connection, name, held[name])
    return held


def holdings(pool: ConnectionPool) -> dict[str, HeldLogin]:
    """What this host tells the others it holds, by digest."""
    with pool.connection() as connection, connection.transaction():
        _lock_changes(connection)
        logins = read_logins()
        held = _look(connection, logins)
    _name_active(pool, held, shared_login(logins.get(CLAUDE)))
    own_kind = HeldLogin(digest=None, changed_at=datetime.now(UTC), keeps_own=True)
    return held | {name: own_kind for name in PROVIDERS if name in logins and name not in held}


_naming_waits_until = -math.inf
"""On the monotonic clock: until then the account of the active login is not asked for again."""


def _name_active(pool: ConnectionPool, held: dict[str, HeldLogin], login: OAuthLogin | KeyLogin | None) -> None:
    """Record whose login Pi uses, soon after each change: once ended, Anthropic no longer says."""
    global _naming_waits_until
    if not isinstance(login, OAuthLogin) or held[CLAUDE].account is not None or time.monotonic() < _naming_waits_until:
        return
    name = UNNAMED
    with suppress(ProfileUnavailable):
        name = account_name(login)
    if name.startswith(UNNAMED):
        _naming_waits_until = time.monotonic() + _CLAUDE_RETRY_SECONDS
        return
    with pool.connection() as connection:
        connection.execute(
            "UPDATE login_changes SET account = %s WHERE provider = %s AND digest = %s", (name, CLAUDE, held[CLAUDE].digest)
        )
    held[CLAUDE] = held[CLAUDE].model_copy(update={"account": name})


def newer_than(pool: ConnectionPool, theirs: dict[str, HeldLogin]) -> dict[str, NewerLogin]:
    """The logins this host has newer than the asking one, and all of Claude's when one of them differs."""
    with pool.connection() as connection, connection.transaction():
        _lock_changes(connection)
        logins = read_logins()
        held = _look(connection, logins)
    wanted = {name: own for name, own in held.items() if name not in theirs or not theirs[name].keeps_own}
    is_claude_other = any(
        name not in theirs or (own.digest, own.chosen_at) != (theirs[name].digest, theirs[name].chosen_at)
        for name, own in wanted.items()
        if _is_claude(name)
    )
    return {
        name: NewerLogin(
            login=shared_login(logins.get(name)), changed_at=own.changed_at, chosen_at=own.chosen_at, account=own.account
        )
        for name, own in wanted.items()
        if (is_claude_other if _is_claude(name) else name not in theirs or _rank(own) > _rank(theirs[name]))
    }


_claude_waits_until = -math.inf
"""On the monotonic clock: until then no Claude login is taken over (`_CLAUDE_RETRY_SECONDS`)."""


def take_over(pool: ConnectionPool, incoming: dict[str, NewerLogin]) -> None:
    """Store another host's logins where they are newer than this host's."""
    global _claude_waits_until
    if time.monotonic() >= _claude_waits_until:
        try:
            _store(pool, incoming)
        except ProfileUnavailable as error:
            _claude_waits_until = time.monotonic() + _CLAUDE_RETRY_SECONDS
            _note("naming a Claude login", type(error).__name__)
        else:
            _note("naming a Claude login", None)
            return
    # All of Claude's logins wait together: a switch taken over in part could drop one
    _store(pool, {name: change for name, change in incoming.items() if not _is_claude(name)})


def _store(pool: ConnectionPool, incoming: dict[str, NewerLogin]) -> None:
    with pool.connection() as connection, connection.transaction():
        _lock_changes(connection)
        with edited_logins() as logins:
            held = _look(connection, logins)
            ours = {
                name: NewerLogin(login=shared_login(logins.get(name)), **state.model_dump(exclude={"digest", "keeps_own"}))
                for name, state in held.items()
            }
            # A key of this machine's own kind stays
            theirs = {name: new for name, new in incoming.items() if _is_shared(name) and (name in held or name not in logins)}
            result = {
                name: new
                for name, new in theirs.items()
                if not _is_claude(name) and (name not in ours or _rank(_state(new)) > _rank(held[name]))
            }
            result |= _merged_claude(
                {name: own for name, own in ours.items() if _is_claude(name)},
                {name: new for name, new in theirs.items() if _is_claude(name)},
            )
            taken = {name: new for name, new in result.items() if new != ours.get(name)}
            for name, new in taken.items():
                if new.login is None:
                    logins.pop(name, None)
                else:
                    logins[name] = new.login.model_dump(mode="json")
        for name, new in taken.items():
            _remember(connection, name, _state(new))


def _state(new: NewerLogin) -> HeldLogin:
    return HeldLogin(digest=_digest(new.login), changed_at=new.changed_at, chosen_at=new.chosen_at, account=new.account)


def _merged_claude(ours: dict[str, NewerLogin], theirs: dict[str, NewerLogin]) -> dict[str, NewerLogin]:
    """What two hosts hold of Claude together, the same whichever of them merges. A place one does not name is unknown to it.

    - The active account is the one chosen last; of each account the login that ends last is kept
    - A removal counts against logins parked before it, and against an active one chosen before it
    - A sign-out drops the login of its account that the other host still uses
    """
    if not theirs:
        return ours
    logins: dict[str, list[OAuthLogin]] = {}
    kept: set[str] = set()
    dates: dict[str, datetime] = {}
    for place in {*ours, *theirs} - {CLAUDE}:
        states = [side[place] for side in (ours, theirs) if place in side]
        dates[place] = max(state.changed_at for state in states)
        removed_at = max((state.changed_at for state in states if state.login is None), default=_FIRST_LOOK)
        logins[place] = [state.login for state in states if isinstance(state.login, OAuthLogin)]
        if any(state.login is not None and state.changed_at > removed_at for state in states):
            kept.add(place)

    sides = [(ours, theirs), (theirs, ours)]
    ranked = sorted((pair for pair in sides if CLAUDE in pair[0]), key=lambda pair: _rank(_state(pair[0][CLAUDE])))
    if not ranked:
        return _parked(logins, kept, dates)
    active = ranked[-1][0][CLAUDE]
    account, options = active.account, [active.login] if isinstance(active.login, OAuthLogin) else []
    changed_at = active.changed_at
    if len(ranked) == 2 and isinstance(left := ranked[0][0][CLAUDE].login, OAuthLogin) and left != active.login:
        own, other = ranked[0]
        left_account = own[CLAUDE].account
        changed_at = max(changed_at, own[CLAUDE].changed_at)
        if own[CLAUDE].chosen_at != active.chosen_at:
            left_account = left_account or account_name(left)
            if options:
                account = account or account_name(options[0])
            is_kept = active.login is not None or left_account != active.account
        else:
            # After a logout the login is meant to go
            is_kept = left_account is not None and account is not None and bool(options)
            if options and not is_kept:
                # Without both names a renewal of the same account
                options.append(left)
                account = left_account if _last_ending(options) == left else account
        if is_kept and left_account == account and options:
            options.append(left)
        elif is_kept:
            place = f"{PARKED_PREFIX}{left_account}"
            # A removal this login's own host knew of came before the login
            known = own[place].changed_at if place in own else _FIRST_LOOK
            chosen_at = max(known, own[CLAUDE].chosen_at or _FIRST_LOOK)
            if place in kept or place not in other or other[place].changed_at <= chosen_at:
                logins.setdefault(place, []).append(left)
                kept.add(place)
                dates[place] = max(chosen_at, dates.get(place, _FIRST_LOOK) + timedelta(microseconds=1))
    if options:
        # Also one that counts as removed: a switch to an account leaves its place as a removal does
        options += logins.get(f"{PARKED_PREFIX}{account}", [])
        kept.discard(f"{PARKED_PREFIX}{account}")
        best = _last_ending(options)
        if best != active.login:
            changed_at += timedelta(microseconds=1)  # above both, so every host takes it
            active = active.model_copy(update={"login": best, "changed_at": changed_at})
        active = active.model_copy(update={"account": None if account and account.startswith(UNNAMED) else account})
    return _parked(logins, kept, dates) | {CLAUDE: active}


def _parked(logins: dict[str, list[OAuthLogin]], kept: set[str], dates: dict[str, datetime]) -> dict[str, NewerLogin]:
    return {
        place: NewerLogin(login=_last_ending(logins[place]) if place in kept else None, changed_at=changed_at)
        for place, changed_at in dates.items()
    }


def _last_ending(logins: list[OAuthLogin]) -> OAuthLogin:
    return max(logins, key=lambda login: (login.expires, _digest(login)))


def _ending_soon() -> list[str]:
    """The shared logins that must be renewed now."""
    limit = (datetime.now(UTC) + _RENEW_BEFORE).timestamp() * 1000
    logins = read_logins()
    return [name for name in PROVIDERS if isinstance(login := shared_login(logins.get(name)), OAuthLogin) and login.expires < limit]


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


class RenewalTurn:
    """Whether this host is the one of the network that may renew logins now; `sync_forever` keeps it current."""

    def __init__(self) -> None:
        self._confirmed_at = -math.inf

    def note(self, is_own: bool) -> None:
        self._confirmed_at = time.time() if is_own else -math.inf

    def is_own(self) -> bool:
        # On the wall clock: after a sleep the turn has to be confirmed again
        return time.time() - self._confirmed_at <= _SLEPT_SECONDS


class _Sync:
    """The looks of one job, with what each remembers for the next."""

    def __init__(self, client: httpx.AsyncClient, pool: ConnectionPool, turn: RenewalTurn) -> None:
        self._client = client
        self._pool = pool
        self._turn = turn
        self._has_met_others = False
        self._lone_looks = 0
        self._renew_at = 0.0
        self._own_address: str | None = None
        self._others: list[str] = []
        self._hosts_read_at = -math.inf
        self._silent_looks: Counter[str] = Counter()
        self._looked_at = time.time()  # unlike the monotonic clock it goes on while the machine sleeps

    async def look_quietly(self) -> None:
        """Look; only the kind of a failure is logged, as `_note` does."""
        try:
            await self._look()
        except LoginsUnreadable:
            pass  # Pi is writing the file
        except Exception as error:
            _note("the sync", type(error).__name__)
        else:
            _note("the sync", None)

    async def _look(self) -> None:
        """Take over what the other hosts have newer, then renew what ends soon if that is this host's part."""
        if time.monotonic() - self._hosts_read_at >= _HOSTS_SECONDS:
            self._own_address, self._others = await machines.host_addresses()
            self._hosts_read_at = time.monotonic()
        # Also while the tailnet is down: a change is dated when it happens, not when the hosts meet again
        held = await asyncio.to_thread(holdings, self._pool)
        own_address, others = self._own_address, self._others
        self._has_met_others |= bool(others)
        # Without a tailnet the others are unknown, which may last only until it is up
        is_lone = not others and (own_address is not None or not self._has_met_others)
        self._lone_looks = self._lone_looks + 1 if is_lone else 0
        if own_address is None or not others:
            self._turn.note(self._lone_looks >= _SILENT_LOOKS)
            return
        if time.time() - self._looked_at > _SLEPT_SECONDS:
            self._silent_looks.clear()
        self._looked_at = time.time()
        answers = await asyncio.gather(*(_ask(self._client, self._pool, address, held) for address in others))
        answering = [address for address, is_answered in zip(others, answers, strict=True) if is_answered]
        has_slept = time.time() - self._looked_at > _SLEPT_SECONDS  # in the middle of asking
        self._silent_looks = Counter(
            {address: self._silent_looks[address] + 1 for address in others if address not in answering}
        )
        is_level = not has_slept and all(looks >= _SILENT_LOOKS for looks in self._silent_looks.values())
        is_first = own_address <= min(answering, default=own_address)
        self._turn.note(is_level and is_first)
        if is_level and is_first and time.monotonic() >= self._renew_at:
            is_renewed = await _renew(self._pool)
            self._renew_at = 0.0 if is_renewed else time.monotonic() + _RENEW_RETRY_SECONDS


async def sync_forever(pool: ConnectionPool, turn: RenewalTurn) -> None:
    """Keep the logins in step with the other hosts, and *turn* current. Production only: they are its peers."""
    async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as client:
        await background.repeat(_Sync(client, pool, turn).look_quietly, LOOK_SECONDS, "The logins could not be synced")
