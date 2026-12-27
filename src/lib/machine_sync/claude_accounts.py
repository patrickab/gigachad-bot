"""The owner's Claude subscriptions, of which Pi uses one at a time.

- Consumes Pi's `auth.json` (`lib.machine_sync.login_sync`), which also names the account of a login, and genai-host's
  renewal
- Provides `accounts`, `switch`, `add_login`, `remove` and `while_active` for the routes. They block, and run in FastAPI's threadpool:
  genai-host's calls go back to the event loop. The sign-in itself is the shared one (login `claude:account`), at whose
  end genai-host posts the login to `add_login`'s route
- The login Pi uses stays at `anthropic`; the others are parked beside it as `anthropic@<name>`, where Pi ignores them and
  `lib.machine_sync.login_sync` shares them with the other hosts. Switching swaps the two, so no login is ever kept twice: a
  renewal may replace the refresh token, which would end a copy
"""

from __future__ import annotations

from contextlib import contextmanager, suppress
from datetime import timedelta
import time
from typing import TYPE_CHECKING, Any

from anyio import from_thread
from pydantic import BaseModel

from lib.foundation.upstream import UpstreamRequestFailed, UpstreamUnavailable
from lib.machine_sync.login_sync import (
    CLAUDE,
    PARKED_PREFIX,
    OAuthLogin,
    ProfileUnavailable,
    account_name,
    date_changes,
    edited_logins,
    mark_chosen,
    read_logins,
    recorded_account,
    shared_login,
    unchanging_logins,
)
from lib.model_access import genai_host

if TYPE_CHECKING:
    from collections.abc import Iterator

    from psycopg import Connection
    from psycopg_pool import ConnectionPool

_USABLE = timedelta(minutes=5)
_RENEWED_FOR = timedelta(hours=1)
_NAME_TRIES = 3
_NAME_PAUSE_SECONDS = 1.0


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
