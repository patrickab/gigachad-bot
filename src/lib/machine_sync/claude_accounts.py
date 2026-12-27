"""The owner's Claude subscriptions, of which Pi uses one at a time.

- Consumes Pi's `auth.json` (`lib.machine_sync.login_sync`), which also names the account of a login, and genai-host's
  renewal
- `leave_used_up_forever` switches by itself once the account in use has reached its limit, on one host of the network
- Provides `accounts`, `switch`, `add_login`, `remove` and `while_active` for the routes. They block, and run in FastAPI's threadpool:
  genai-host's calls go back to the event loop. The sign-in itself is the shared one (login `claude:account`), at whose
  end genai-host posts the login to `add_login`'s route
- The login Pi uses stays at `anthropic`; the others are parked beside it as `anthropic@<name>`, where Pi ignores them and
  `lib.machine_sync.login_sync` shares them with the other hosts. Switching swaps the two, so no login is ever kept twice: a
  renewal may replace the refresh token, which would end a copy
"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager, suppress
from datetime import UTC, datetime, timedelta
import logging
import time
from typing import TYPE_CHECKING, Any

from anyio import from_thread, to_thread
from pydantic import BaseModel

from lib.foundation import background
from lib.foundation.file_lock import async_file_lock
from lib.foundation.upstream import UpstreamRequestFailed, UpstreamUnavailable
from lib.machine_sync.login_sync import (
    CLAUDE,
    PARKED_PREFIX,
    OAuthLogin,
    ProfileUnavailable,
    RenewalTurn,
    account_name,
    date_changes,
    edited_logins,
    mark_chosen,
    read_logins,
    recorded_account,
    shared_login,
    unchanging_logins,
)
from lib.model_access import genai_host, provider_usage

if TYPE_CHECKING:
    from collections.abc import Iterator

    from psycopg import Connection
    from psycopg_pool import ConnectionPool

log = logging.getLogger(__name__)

_USABLE = timedelta(minutes=5)
_RENEWED_FOR = timedelta(hours=1)
_NAME_TRIES = 3
_NAME_PAUSE_SECONDS = 1.0
_LIMIT_LOOK_SECONDS = 60
_LONGEST_REST = timedelta(hours=1)
# Long enough to redeem a banked limit reset, which works only for the account in use
_OWNERS_CHOICE_HOLDS = timedelta(minutes=15)


class ClaudeAccounts(BaseModel):
    active: str | None
    others: list[str]


class AccountUnknown(Exception):
    """No parked login has this name."""


class AccountRefused(Exception):
    """The change is not possible with the logins as they are; the text says why."""


def _active_name(connection: Connection) -> str | None:
    """The name of the login Pi uses, None without a subscription login."""
    if not isinstance(shared_login(read_logins().get(CLAUDE)), OAuthLogin):
        return None
    # The profile tells an ended login from a missing connection
    with suppress(UpstreamRequestFailed, UpstreamUnavailable):
        from_thread.run(genai_host.renew_login, CLAUDE, _USABLE)
    return _name_in(connection, read_logins())


def _name_in(connection: Connection, logins: dict[str, Any]) -> str | None:
    login = shared_login(logins.get(CLAUDE))
    return recorded_account(connection, login) if isinstance(login, OAuthLogin) else None


def accounts(pool: ConnectionPool) -> ClaudeAccounts:
    with pool.connection() as connection:
        active = _active_name(connection)
    parked = {name.removeprefix(PARKED_PREFIX) for name in read_logins() if name.startswith(PARKED_PREFIX)}
    return ClaudeAccounts(active=active, others=sorted(parked - {active}))


@contextmanager
def while_active(pool: ConnectionPool, name: str) -> Iterator[None]:
    """Hold off a switch during the block, which acts for *name*: refused when Pi uses another account."""
    with unchanging_logins(pool) as connection:
        if _active_name(connection) != name:
            raise AccountRefused(f"Pi does not use {name} now")
        yield


def switch(pool: ConnectionPool, name: str) -> None:
    """Have Pi use the parked login *name* and park the one it used."""
    # The other hosts get the login only once it is renewed: two hosts renewing it at once could end it
    with unchanging_logins(pool) as connection:
        _active_name(connection)
        with edited_logins() as logins:
            chosen = logins.get(PARKED_PREFIX + name)
            if chosen is None:
                raise AccountUnknown(f"{name} is not among the accounts")
            before = logins.get(CLAUDE)
            _refuse_foreign(before)
            active_name = _name_in(connection, logins)  # Pi may have signed in anew since
            _put_active(logins, chosen, name, active_name)
        try:
            from_thread.run(genai_host.renew_login, CLAUDE, _RENEWED_FOR)
        except (UpstreamRequestFailed, UpstreamUnavailable) as error:
            with edited_logins() as logins:
                is_refused = logins.get(CLAUDE) == chosen  # else renewed after all, or signed in anew meanwhile
                if is_refused:
                    logins[PARKED_PREFIX + name] = chosen
                    logins.pop(CLAUDE)
                    if before is not None:
                        logins[CLAUDE] = before
                        if active_name is not None and active_name != name:
                            logins.pop(PARKED_PREFIX + active_name, None)
            if is_refused:
                raise AccountRefused(f"{name} could not be signed in. If this stays, add the account again") from error
        if not mark_chosen(connection, name):
            raise AccountRefused(f"Pi was signed out during the switch to {name}")


def add_login(pool: ConnectionPool, raw_login: object) -> None:
    """Park a newly signed in login, or have Pi use it when it has none or an older one of the same account."""
    login = shared_login(raw_login)
    if not isinstance(login, OAuthLogin):
        raise AccountRefused("Anthropic answered no subscription login")
    name = _name_of_new(login)
    with unchanging_logins(pool) as connection:
        # Without the active account's name the new login is parked, which loses neither
        with suppress(ProfileUnavailable):
            _active_name(connection)
        with edited_logins() as logins:
            active_name = None
            with suppress(ProfileUnavailable):
                active_name = _name_in(connection, logins)
            if CLAUDE not in logins or active_name == name:
                _put_active(logins, login.model_dump(mode="json"), name, name)
            else:
                logins[PARKED_PREFIX + name] = login.model_dump(mode="json")


def _name_of_new(login: OAuthLogin) -> str:
    """Its name, asked for more than once: the sign-in is used up, so giving up loses the login."""
    for _ in range(_NAME_TRIES - 1):
        with suppress(ProfileUnavailable):
            return account_name(login)
        time.sleep(_NAME_PAUSE_SECONDS)
    return account_name(login)


def remove(pool: ConnectionPool, name: str) -> None:
    """Forget the parked login *name*, on every host."""
    with unchanging_logins(pool) as connection:
        with edited_logins() as logins:
            if logins.pop(PARKED_PREFIX + name, None) is None:
                raise AccountUnknown(f"{name} is not among the accounts")
        # A renewal before the next look would make it seem a switch
        date_changes(connection)


def _refuse_foreign(active: object) -> None:
    if active is not None and not isinstance(shared_login(active), OAuthLogin):
        raise AccountRefused("Pi uses an Anthropic API key here, not a subscription")


def _put_active(logins: dict[str, Any], login: dict[str, Any], name: str, active_name: str | None) -> None:
    """Give Pi *login* of account *name*, parking the one it has of another account."""
    before = logins.get(CLAUDE)
    logins.pop(PARKED_PREFIX + name, None)
    if before is not None and active_name is not None and active_name != name:
        logins[PARKED_PREFIX + active_name] = before
    logins[CLAUDE] = login


class LimitWatch:
    """Moves Pi to another account when the one it uses has reached its limit."""

    def __init__(self, pool: ConnectionPool, turn: RenewalTurn) -> None:
        self._pool = pool
        self._turn = turn
        self._rests_until: dict[str, datetime] = {}
        self._failed_switches: Counter[str] = Counter()
        self._active: str | None = None
        self._owners_choice_until: datetime | None = None

    def look(self) -> None:
        """Switch if the account in use is used up and another one may have room; else change nothing.

        An account someone else chose since the last look is kept for a while, used up or not.
        """
        # A switch renews the login it takes, and two hosts renewing one could end it
        if not self._turn.is_own():
            self._active = None
            return
        is_used_up = provider_usage.used_up_until(CLAUDE) is not None
        held = accounts(self._pool)
        now = datetime.now(UTC)
        if held.active is not None:
            if self._active not in (None, held.active):
                self._owners_choice_until = now + _OWNERS_CHOICE_HOLDS
            self._active = held.active
            if not is_used_up:
                self._rests_until.pop(held.active, None)
        if not is_used_up or (self._owners_choice_until is not None and now < self._owners_choice_until):
            return
        candidates = [name for name in held.others if self._rests_until.get(name, now) <= now]
        if held.active is None or not candidates:
            return
        # The first answer may be a cached one about the account used before
        used_up_until = provider_usage.used_up_until(CLAUDE, refresh=True)
        if used_up_until is None:
            return
        self._rests_until[held.active] = used_up_until
        for name in candidates:
            try:
                switch(self._pool, name)
            except (AccountRefused, AccountUnknown) as error:
                log.warning("Claude account %s cannot replace the used-up %s: %s", name, held.active, error)
                self._rest_after_failure(name, now)
                continue
            self._active = name
            self._failed_switches.pop(name, None)
            provider_usage.forget_report(CLAUDE)
            log.warning("Claude account %s is used up until %s, Pi now uses %s", held.active, used_up_until, name)
            return

    def _rest_after_failure(self, name: str, now: datetime) -> None:
        """Try *name* again at the next look, then ever later: a lost connection passes, an ended login does not."""
        pause = timedelta(seconds=_LIMIT_LOOK_SECONDS) * 2 ** min(self._failed_switches[name], 10)
        self._failed_switches[name] += 1
        self._rests_until[name] = now + min(pause, _LONGEST_REST)


async def leave_used_up_forever(pool: ConnectionPool, turn: RenewalTurn) -> None:
    """Keep Pi off used-up accounts while it is this host's *turn*, in one backend process at a time."""
    watch = LimitWatch(pool, turn)

    async def look() -> None:
        try:
            await to_thread.run_sync(watch.look)
        except (provider_usage.UsageUnavailable, ProfileUnavailable) as error:
            log.info("The Claude limit could not be checked: %s", error)

    async with async_file_lock("claude-limit-watch", _LIMIT_LOOK_SECONDS):
        await background.repeat(look, _LIMIT_LOOK_SECONDS, "The Claude limit could not be checked")
