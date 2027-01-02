"""The owner's Claude subscriptions, of which Pi uses one at a time while the others are parked beside it.

Once the account in use reaches its limit, Pi is moved to another one; only when none has room does a call get an API key.
The functions that are not async block and must run in a worker thread of the event loop.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from contextlib import contextmanager, suppress
from datetime import UTC, datetime, timedelta
from functools import cached_property, partial
import logging
import math
import time
from typing import TYPE_CHECKING, Any

from anyio import from_thread, to_thread
from pydantic import AwareDatetime, BaseModel, SecretStr, field_serializer

from lib.foundation import background
from lib.foundation.file_lock import async_file_lock
from lib.foundation.upstream import UpstreamRequestFailed, UpstreamUnavailable
from lib.machine_sync import claude_api_keys
from lib.machine_sync.login_sync import (
    CLAUDE,
    CLAUDE_RETRY_SECONDS,
    LOOK_SECONDS,
    PARKED_PREFIX,
    UNNAMED,
    LoginsUnreadable,
    OAuthLogin,
    ProfileUnavailable,
    RenewalTurn,
    account_name,
    active_chosen_at,
    date_changes,
    edited_logins,
    edited_logins_after,
    mark_chosen,
    read_logins,
    recorded_account,
    shared_login,
    unchanging_logins,
    unnamed_account,
)
from lib.model_access import genai_host, provider_usage

if TYPE_CHECKING:
    from collections.abc import Iterator

    from psycopg import Connection
    from psycopg_pool import ConnectionPool

log = logging.getLogger(__name__)

_USABLE = timedelta(minutes=5)
_RENEWED_FOR = timedelta(hours=1)
# Anthropic refuses usage lookups that come too often; a refused call asks for a look at once
_REGULAR_LOOKS_APART = timedelta(minutes=5)
_LIMIT_RETRY_SECONDS = 60
_LONGEST_REST = timedelta(hours=1)
# Long enough to redeem a banked limit reset, which works only for the account in use
_OWNERS_CHOICE_HOLDS = timedelta(minutes=15)
# While the quota cannot be read: calls under way before a switch are refused later, which says nothing of the new account
_SWITCH_SETTLES = timedelta(minutes=1)
_GUESSED_REST = timedelta(minutes=5)
_ASKED_POLL_SECONDS = 1
# Many agents reach the limit at once: one look answers all refused before it, and that all is used up holds a little longer
_LOOKS_APART = timedelta(seconds=5)
_USED_UP_COUNTS_FOR = timedelta(seconds=10)
_RELIEF_WAIT_SECONDS = 20
_LOGIN_ARRIVES_SECONDS = 2 * LOOK_SECONDS
# Then the caller tries the subscription again
_KEY_LENT_FOR = timedelta(minutes=2)


class ClaudeAccounts(BaseModel):
    active: str | None
    others: list[str]


class Relief(BaseModel):
    """What a call that reached the limit does next: repeat with `key` until `until`, or without one on Pi's login."""

    account: str | None = None
    key: SecretStr | None = None
    key_saved_at: AwareDatetime | None = None
    """Identifies the key when its spending is reported."""
    until: AwareDatetime | None = None

    @field_serializer("key", when_used="json")
    def _reveal(self, key: SecretStr | None) -> str | None:
        return None if key is None else key.get_secret_value()


class AccountUnknown(Exception):
    """No parked login has this name."""


class AccountRefused(Exception):
    """The change is not possible with the logins as they are; the text says why."""


def _active_name(connection: Connection) -> str | None:
    """The name of the login Pi uses, renewed if it is about to end; None without a subscription login."""
    _renew_active()
    return _name_in(connection, read_logins())


def _renew_active() -> None:
    """Renew the login Pi uses if it is about to end, so that Anthropic can name it."""
    if not isinstance(shared_login(read_logins().get(CLAUDE)), OAuthLogin):
        return
    # The profile tells an ended login from a missing connection
    with suppress(UpstreamRequestFailed, UpstreamUnavailable):
        from_thread.run(genai_host.renew_login, CLAUDE, _USABLE)


def _name_in(connection: Connection, logins: dict[str, Any]) -> str | None:
    login = shared_login(logins.get(CLAUDE))
    return recorded_account(connection, login) if isinstance(login, OAuthLogin) else None


def accounts(pool: ConnectionPool) -> ClaudeAccounts:
    with pool.connection() as connection:
        active = _active_name(connection)
    _name_parked(pool)
    parked = {name.removeprefix(PARKED_PREFIX) for name in read_logins() if name.startswith(PARKED_PREFIX)}
    return ClaudeAccounts(active=active, others=sorted(parked - {active}))


@contextmanager
def while_active(pool: ConnectionPool, name: str) -> Iterator[None]:
    """Hold off a switch during the block; raises `AccountRefused` when Pi uses another account than *name*."""
    with unchanging_logins(pool) as connection:
        if _active_name(connection) != name:
            raise AccountRefused(f"Pi does not use {name} now")
        yield


def switch(pool: ConnectionPool, name: str) -> None:
    """Have Pi use the parked login *name* and park the one it used.

    When *name* cannot be renewed, everything stays as it was and `AccountRefused` is raised.
    """
    # The other hosts get the login only once it is renewed: two hosts renewing it at once could end it
    with unchanging_logins(pool) as connection:
        _renew_active()
        with edited_logins_after(partial(_name_in, connection)) as (logins, active_name):
            chosen = logins.get(PARKED_PREFIX + name)
            if chosen is None:
                raise AccountUnknown(f"{name} is not among the accounts")
            before = logins.get(CLAUDE)
            _refuse_foreign(before)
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
    """Park a newly signed in login, or have Pi use it when it has none or an older one of the same account.

    While Anthropic does not say whose login it is, it is kept without a name, which `accounts` finds until it expires.
    """
    login = shared_login(raw_login)
    if not isinstance(login, OAuthLogin):
        raise AccountRefused("Anthropic answered no subscription login")
    try:
        name = account_name(login)
    except ProfileUnavailable:
        name = unnamed_account(login)
    with unchanging_logins(pool) as connection:

        def name_if_told(logins: dict[str, Any]) -> str | None:
            with suppress(ProfileUnavailable):
                return _name_in(connection, logins)
            # Without the active account's name the new login is parked, which loses neither
            return None

        _renew_active()
        with edited_logins_after(name_if_told) as (logins, active_name):
            if CLAUDE not in logins or active_name == name:
                _put_active(logins, login.model_dump(mode="json"), name, name)
            else:
                logins[PARKED_PREFIX + name] = login.model_dump(mode="json")


_naming_waits_until: dict[str, float] = {}
"""On the monotonic clock, by place: until then the account of an unnamed parked login is not asked for again."""


def _name_parked(pool: ConnectionPool) -> None:
    """Move each login parked without a name to its account, where the one that ends last stays.

    An expired login keeps its place, as does one whose move Anthropic gives no answer for.
    """
    for place, raw_login in read_logins().items():
        login = shared_login(raw_login)
        if not place.startswith(PARKED_PREFIX + UNNAMED) or not isinstance(login, OAuthLogin):
            continue
        is_expired = login.expires <= time.time() * 1000
        is_waiting = time.monotonic() < _naming_waits_until.get(place, -math.inf)
        if is_expired or is_waiting:
            continue
        name = UNNAMED
        with suppress(ProfileUnavailable):
            name = account_name(login)
        if name.startswith(UNNAMED):
            _naming_waits_until[place] = time.monotonic() + CLAUDE_RETRY_SECONDS
        else:
            # The move may have to ask Anthropic for the active login's name
            with suppress(ProfileUnavailable):
                _move_to_account(pool, place, login, name)


def _move_to_account(pool: ConnectionPool, place: str, login: OAuthLogin, name: str) -> None:
    """Move *login* from *place* to account *name*, unless it left that place meanwhile."""
    with unchanging_logins(pool) as connection:
        with edited_logins_after(partial(_name_in, connection)) as (logins, active_name):
            if shared_login(logins.get(place)) != login:
                return
            is_active = active_name == name
            account_place = CLAUDE if is_active else PARKED_PREFIX + name
            known = shared_login(logins.get(account_place))
            is_newest = not isinstance(known, OAuthLogin) or known.expires < login.expires
            if is_newest:
                logins[account_place] = logins[place]
            del logins[place]
        if is_active and is_newest:
            mark_chosen(connection, name)
        else:
            # A renewal before the next look would make it seem a switch
            date_changes(connection)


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


def _known_rests(pool: ConnectionPool) -> dict[str, datetime]:
    with pool.connection() as connection:
        return dict(
            connection.execute("SELECT account, rests_until FROM claude_account_limits WHERE rests_until > now()").fetchall()
        )


def _session_windows(pool: ConnectionPool) -> dict[str, bool]:
    """Whether each account Pi has used so far has a 5 h window."""
    with pool.connection() as connection:
        return dict(connection.execute("SELECT account, has_session_window FROM claude_account_limits").fetchall())


def _note_limits(pool: ConnectionPool, active: str, rests_until: datetime | None) -> None:
    has_session_window = provider_usage.has_window(CLAUDE, "5h")
    with pool.connection() as connection:
        connection.execute(
            "INSERT INTO claude_account_limits VALUES (%s, %s, %s) ON CONFLICT (account) DO UPDATE"
            " SET has_session_window = excluded.has_session_window, rests_until = excluded.rests_until",
            (active, has_session_window, rests_until),
        )


class LimitWatch:
    """Moves Pi to another account when the one it uses has reached its limit.

    Accounts with a 5 h window come first, since what is left of a window is lost at its reset; those with a weekly limit
    alone fill the gaps, and Pi leaves them again once a 5 h window has reset.
    """

    def __init__(self, pool: ConnectionPool, turn: RenewalTurn) -> None:
        self._pool = pool
        self._turn = turn
        self._failed_switches: Counter[str] = Counter()
        self._active: str | None = None
        self._active_chosen_at: datetime | None = None
        self._owners_choice_until: datetime | None = None
        # Apart from `_rests_until`, since a guess must not count towards all accounts being used up
        self._guessed_rests_until: dict[str, datetime] = {}
        # The accounts there were when all were found used up, and until when
        self._found: tuple[set[str | None], datetime] | None = None

    @cached_property
    def _rests_until(self) -> dict[str, datetime]:
        """Until when each used-up account rests, kept over a restart.

        Read at the first look: a process that waits to take over would else start with what held when it started.
        """
        return _known_rests(self._pool)

    def look(self, is_asked: bool = False) -> datetime | None:
        """Switch if the account in use is used up and another one may have room; else change nothing.

        Returns until when no account has room, None while one has or may have. An account someone else chose since the last
        look is kept for a while, used up or not. *is_asked*: a call was just refused, so a cached report is too old.
        Raises `UsageUnavailable` when Anthropic does not tell the quota and nothing found before still holds; an asked
        look then takes the refusal as the sign that the account in use is used up, and may have switched.
        """
        # A switch renews the login it takes, and two hosts renewing one could end it
        may_switch = self.may_switch
        try:
            used_up_until = self._leave_used_up(is_asked) if may_switch else self._ask_switching_host(is_asked)
        except provider_usage.UsageUnavailable:
            if self._found is None or self._found[0] != self._names() or self._found[1] <= datetime.now(UTC):
                if may_switch:
                    self._look_without_quota(is_asked)
                raise
            return self._found[1]
        self._found = None if used_up_until is None else (self._names(), used_up_until)
        if may_switch:
            claude_api_keys.note_finding(self._pool, used_up_until)
        return used_up_until

    @property
    def may_switch(self) -> bool:
        return self._turn.is_own()

    def _names(self) -> set[str | None]:
        """All accounts, without renewing a login."""
        logins = read_logins()
        active = None
        with suppress(ProfileUnavailable), self._pool.connection() as connection:
            active = _name_in(connection, logins)
        return {active, *(name.removeprefix(PARKED_PREFIX) for name in logins if name.startswith(PARKED_PREFIX))}

    def _ask_switching_host(self, is_asked: bool) -> datetime | None:
        self._active = None
        # This host knows only the account in use; whether a parked one has room, the host that may switch found out
        used_up_until = provider_usage.used_up_until(CLAUDE, refresh=is_asked)
        if used_up_until is None or not any(name.startswith(PARKED_PREFIX) for name in read_logins()):
            return used_up_until
        return claude_api_keys.all_used_up_until(self._pool)

    def _leave_used_up(self, is_asked: bool) -> datetime | None:
        is_used_up = provider_usage.used_up_until(CLAUDE, refresh=is_asked) is not None
        held = accounts(self._pool)
        now = datetime.now(UTC)
        if held.active is None:
            return None
        self._note_active(held.active, now)
        if not is_used_up:
            self._rests_until.pop(held.active, None)
            _note_limits(self._pool, held.active, rests_until=None)
        has_session_window = _session_windows(self._pool)
        candidates = self._candidates(held.others, has_session_window, now)
        if candidates and self._is_owners_choice_held(now):
            return None
        if not is_used_up:
            if not has_session_window.get(held.active, True):
                with_session_window = [name for name in candidates if has_session_window.get(name)]
                self._return_to_session_window(held.active, self._without_guessed_rests(with_session_window, now), now)
            return None
        # The first answer may be up to a minute old
        used_up_until = provider_usage.used_up_until(CLAUDE, refresh=True)
        if used_up_until is None:
            return None
        self._rests_until[held.active] = used_up_until
        _note_limits(self._pool, held.active, rests_until=used_up_until)
        chosen = self._switch_to_first(candidates, held.active, now)
        if chosen is not None:
            log.warning("Claude account %s is used up until %s, Pi now uses %s", held.active, used_up_until, chosen)
            # It may be used up too. Ends, since every account left this way rests
            return self._leave_used_up(is_asked=True)
        return min([used_up_until, *(self._rests_until[name] for name in held.others)])

    def _look_without_quota(self, is_asked: bool) -> None:
        """Notice an owner's choice and, if a call was refused, move Pi to the next account that may have room."""
        held = accounts(self._pool)
        now = datetime.now(UTC)
        if held.active is None:
            return
        self._note_active(held.active, now)
        is_settling = self._active_chosen_at is not None and now - self._active_chosen_at < _SWITCH_SETTLES
        if not is_asked or is_settling or self._is_owners_choice_held(now):
            return
        candidates = self._candidates(held.others, _session_windows(self._pool), now)
        chosen = self._switch_to_first(self._without_guessed_rests(candidates, now), held.active, now)
        if chosen is None:
            return
        self._guessed_rests_until[held.active] = now + _GUESSED_REST
        log.warning(
            "A call on Claude account %s was refused and its quota could not be read, Pi now uses %s", held.active, chosen
        )

    def _note_active(self, active: str, now: datetime) -> None:
        """Remember the account in use, and hold it for a while when the owner chose it since the last look."""
        chosen_at = active_chosen_at(self._pool)
        if self._is_changed_by_owner(active, chosen_at):
            self._owners_choice_until = now + _OWNERS_CHOICE_HOLDS
        self._active, self._active_chosen_at = active, chosen_at

    def _is_owners_choice_held(self, now: datetime) -> bool:
        return self._owners_choice_until is not None and now < self._owners_choice_until

    def _candidates(self, others: list[str], has_session_window: dict[str, bool], now: datetime) -> list[str]:
        """Those of *others* that may have room, in the order to try them."""
        rested = [name for name in others if self._rests_until.get(name, now) <= now]
        # An account never used counts as one with a 5 h window: using it tells
        return sorted(rested, key=lambda name: not has_session_window.get(name, True))

    def _without_guessed_rests(self, names: list[str], now: datetime) -> list[str]:
        return [name for name in names if self._guessed_rests_until.get(name, now) <= now]

    def _return_to_session_window(self, active: str, candidates: list[str], now: datetime) -> None:
        chosen = self._switch_to_first(candidates, active, now)
        if chosen is None:
            return
        log.info("The 5 h window of Claude account %s has reset, Pi uses it again instead of %s", chosen, active)
        # Its week may be used up, or its window by another device: then the look moves on
        self._leave_used_up(is_asked=True)

    def _switch_to_first(self, candidates: list[str], active: str, now: datetime) -> str | None:
        """Switch from *active* to the first of *candidates* whose login still works; None when none does."""
        for name in candidates:
            try:
                switch(self._pool, name)
            except (AccountRefused, AccountUnknown) as error:
                log.warning("Claude account %s cannot replace %s: %s", name, active, error)
                self._rest_after_failure(name, now)
                continue
            self._active, self._active_chosen_at = name, active_chosen_at(self._pool)
            self._failed_switches.pop(name, None)
            return name
        return None

    def _is_changed_by_owner(self, active: str, chosen_at: datetime | None) -> bool:
        """Whether someone else changed the account in use since the last look; not when it only got its name."""
        if self._active is None or self._active == active:
            return False
        is_only_named = self._active.startswith(UNNAMED) and self._active_chosen_at == chosen_at
        return not is_only_named

    def _rest_after_failure(self, name: str, now: datetime) -> None:
        """Try *name* again in a minute, then ever later: a lost connection passes, an ended login does not."""
        pause = timedelta(seconds=_LIMIT_RETRY_SECONDS) * 2 ** min(self._failed_switches[name], 10)
        self._failed_switches[name] += 1
        self._rests_until[name] = now + min(pause, _LONGEST_REST)


async def leave_used_up_forever(pool: ConnectionPool, turn: RenewalTurn) -> None:
    """Keep Pi off used-up accounts while it is this host's *turn*, in one backend process at a time."""
    watch = LimitWatch(pool, turn)

    async def look_when_due() -> None:
        if await to_thread.run_sync(_is_look_due, pool):
            await to_thread.run_sync(look_and_answer, pool, watch)

    async with async_file_lock("claude-limit-watch", _LIMIT_RETRY_SECONDS):
        await background.repeat(
            look_when_due, _ASKED_POLL_SECONDS, "The Claude limit could not be checked", retry_seconds=_LIMIT_RETRY_SECONDS
        )


def look_and_answer(pool: ConnectionPool, watch: LimitWatch) -> None:
    """Have *watch* look and note the outcome for the calls that wait for it."""
    with pool.connection() as connection:
        # As text, since '-infinity' has no datetime
        [(is_asked, asked_at)] = connection.execute(
            "SELECT asked_at > answered_at, asked_at::text FROM claude_limit_look"
        ).fetchall()
    looked_at = datetime.now(UTC)
    used_up_until = None
    try:
        used_up_until = watch.look(is_asked)
    except (provider_usage.UsageUnavailable, ProfileUnavailable, LoginsUnreadable) as error:
        log.info("The Claude limit could not be checked: %s", error)
    with pool.connection() as connection:
        connection.execute(
            "UPDATE claude_limit_look SET looked_at = %s, answered_at = %s::timestamptz, used_up_until = %s,"
            " is_switching_host = %s",
            (looked_at, asked_at, used_up_until, watch.may_switch),
        )


def _is_look_due(pool: ConnectionPool) -> bool:
    with pool.connection() as connection:
        [(is_due,)] = connection.execute(
            "SELECT (asked_at > answered_at AND looked_at < now() - %s) OR looked_at < now() - %s FROM claude_limit_look",
            (_LOOKS_APART, _REGULAR_LOOKS_APART),
        ).fetchall()
    return is_due


def _answer_for(pool: ConnectionPool, refused_at: datetime) -> list[tuple[datetime | None]]:
    """The outcome of a look that counts for a call refused at *refused_at*; empty while there is none."""
    with pool.connection() as connection:
        return connection.execute(
            "SELECT used_up_until FROM claude_limit_look"
            " WHERE answered_at >= %s OR (answered_at >= %s AND used_up_until > now())",
            (refused_at, refused_at - _USED_UP_COUNTS_FOR),
        ).fetchall()


async def relieve(pool: ConnectionPool) -> Relief:
    """Find a call that Anthropic refused for its limit another way: another account, else an API key with credit left."""
    refused_at = datetime.now(UTC)
    give_up_at = time.monotonic() + _RELIEF_WAIT_SECONDS
    answer = await to_thread.run_sync(_answer_for, pool, refused_at)
    login = None
    has_asked_others = False
    if not answer:
        login = await to_thread.run_sync(_login_in_use)
        if not await to_thread.run_sync(_is_switching_host, pool):
            has_asked_others = await claude_api_keys.ask_other_hosts(pool)
        answer = await _asked_look(pool, refused_at, give_up_at)
    if not answer:
        log.warning("No limit watch answered, so a refused Claude call gets no API key")
        return Relief()
    [(used_up_until,)] = answer
    if used_up_until is not None:
        return await to_thread.run_sync(_lend, pool, used_up_until)
    if has_asked_others and await to_thread.run_sync(_is_login_used_up):
        await _other_login(login, min(give_up_at, time.monotonic() + _LOGIN_ARRIVES_SECONDS))
    return Relief()


async def _asked_look(pool: ConnectionPool, refused_at: datetime, give_up_at: float) -> list[tuple[datetime | None]]:
    """Have the limit watch look and wait for its answer; empty when none comes until *give_up_at*."""
    await to_thread.run_sync(_ask_for_look, pool, refused_at)
    while not (answer := await to_thread.run_sync(_answer_for, pool, refused_at)) and time.monotonic() < give_up_at:
        await asyncio.sleep(_ASKED_POLL_SECONDS / 4)
    return answer


def _ask_for_look(pool: ConnectionPool, refused_at: datetime) -> None:
    with pool.connection() as connection:
        connection.execute("UPDATE claude_limit_look SET asked_at = greatest(asked_at, %s)", (refused_at,))


def _is_switching_host(pool: ConnectionPool) -> bool:
    with pool.connection() as connection:
        [(is_switching_host,)] = connection.execute("SELECT is_switching_host FROM claude_limit_look").fetchall()
    return is_switching_host


def _login_in_use() -> object:
    with suppress(LoginsUnreadable):
        return read_logins().get(CLAUDE)
    return None


def _is_login_used_up() -> bool:
    with suppress(provider_usage.UsageUnavailable):
        return provider_usage.used_up_until(CLAUDE) is not None
    return False


async def _other_login(login: object, give_up_at: float) -> None:
    """Wait until the login the switching host chose has replaced *login* here."""
    while time.monotonic() < give_up_at and await to_thread.run_sync(_login_in_use) in (login, None):
        await asyncio.sleep(_ASKED_POLL_SECONDS / 4)


def _lend(pool: ConnectionPool, used_up_until: datetime) -> Relief:
    active = None
    # The name only decides whose key comes first
    with suppress(ProfileUnavailable, LoginsUnreadable), pool.connection() as connection:
        active = _name_in(connection, read_logins())
    lent = claude_api_keys.key_to_spend(pool, active)
    if lent is None:
        return Relief()
    until = min(used_up_until, datetime.now(UTC) + _KEY_LENT_FOR)
    return Relief(account=lent.account, key=lent.key, key_saved_at=lent.saved_at, until=until)


def can_lend(pool: ConnectionPool) -> bool:
    """Whether a refused call would get an API key now: all accounts are used up and a key has credit left."""
    with pool.connection() as connection:
        is_used_up = connection.execute("SELECT 1 FROM claude_limit_look WHERE used_up_until > now()").fetchall()
    return bool(is_used_up) and claude_api_keys.key_to_spend(pool) is not None


async def look_for_other_host(pool: ConnectionPool) -> claude_api_keys.Finding | None:
    """What this host finds now that a call was refused on another one; None unless it may switch accounts."""
    # Asking further hosts here would send the question in circles
    if not await to_thread.run_sync(_is_switching_host, pool):
        return None
    answer = await _asked_look(pool, datetime.now(UTC), time.monotonic() + claude_api_keys.OTHER_HOST_SECONDS)
    return await to_thread.run_sync(claude_api_keys.finding, pool) if answer else None
