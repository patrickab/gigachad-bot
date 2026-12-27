"""API keys of the owner's Claude accounts: their credits pay for calls once every subscription is used up.

- Consumes the tables `claude_api_keys`, `claude_api_spend` and `claude_limit_look`, and the hosts of
  `lib.machine_sync.machines`
- Provides the keys' management for the routes, `key_to_spend` for a call, `record_spend`, `newer_than` for
  `POST /api/machines/claude-api-keys` and the background job `sync_forever`
- Hosts only ask, as in `login_sync`: a host names the keys it holds by their dates, and only a newer key travels, in the
  answer. So no key reaches a machine of the tailnet that merely looks like a host
- The exchange also carries the `Finding` of the host that may switch accounts: only it knows that all are used up
- A key leaves this module only through `key_to_spend` and `newer_than`, never in `ApiCredit` or a log
- Anthropic tells nobody the balance, so what is left is an estimate: the monthly credit minus the calls recorded here
"""

from __future__ import annotations

import asyncio
from calendar import monthrange
from datetime import UTC, date, datetime, timedelta
import logging
from typing import TYPE_CHECKING
from uuid import UUID  # noqa: TC003 - Pydantic resolves it at runtime

import httpx
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, SecretStr, TypeAdapter, ValidationError, field_serializer

from lib.foundation import background
from lib.machine_sync import machines

if TYPE_CHECKING:
    from psycopg import Connection
    from psycopg_pool import ConnectionPool

log = logging.getLogger(__name__)

KEY_PATTERN = r"^sk-ant-api[A-Za-z0-9_-]{20,}$"
_SYNC_SECONDS = 30
_TIMEOUT_SECONDS = 10
_VISIBLE_ENDING = 4
# Longer than any credit month
_SPEND_EXCHANGED_DAYS = 62
OTHER_HOST_SECONDS = 10
"""How long the host that may switch accounts looks for another one."""


class ApiCredit(BaseModel):
    """An account's key as the owner sees it. `spent_usd` counts only calls made through gigachad."""

    account: str
    key_ending: str
    monthly_usd: float
    renewal_day: int
    spent_usd: float
    renews_at: AwareDatetime
    is_exhausted: bool


class SpendableKey(BaseModel):
    account: str
    key: SecretStr
    saved_at: AwareDatetime


class StoredKey(BaseModel):
    """A key on its way to another host; `api_key` is None once removed."""

    model_config = ConfigDict(hide_input_in_errors=True)

    account: str
    api_key: SecretStr | None
    monthly_usd: float = Field(gt=0)
    renewal_day: int = Field(ge=1, le=31)
    changed_at: AwareDatetime
    exhausted_at: AwareDatetime | None

    @field_serializer("api_key", when_used="json")
    def _reveal(self, key: SecretStr | None) -> str | None:
        return None if key is None else key.get_secret_value()


class HeldKey(BaseModel):
    """What a host tells of a key when it asks another one."""

    changed_at: AwareDatetime
    exhausted_at: AwareDatetime | None


class DaySpend(BaseModel):
    account: str
    host: UUID
    day: date
    usd: float = Field(ge=0)


class Finding(BaseModel):
    """Until when all accounts are used up, None while one has room."""

    found_at: AwareDatetime
    used_up_until: AwareDatetime | None


class Exchange(BaseModel):
    """The answer to a host that asked."""

    model_config = ConfigDict(hide_input_in_errors=True)

    keys: list[StoredKey]
    spend: list[DaySpend]
    finding: Finding | None = None


_HELD = TypeAdapter(dict[str, HeldKey])


class KeyUnknown(Exception):
    """The account has no API key."""


def _renewal(year: int, month: int, day: int) -> datetime:
    return datetime(year, month, min(day, monthrange(year, month)[1]), tzinfo=UTC)


def credit_cycle(renewal_day: int, now: datetime) -> tuple[datetime, datetime]:
    """Start and end of the credit month *now* lies in. A day the month lacks is its last one."""
    this_month = _renewal(now.year, now.month, renewal_day)
    if now >= this_month:
        following = now.replace(day=1) + timedelta(days=32)
        return this_month, _renewal(following.year, following.month, renewal_day)
    previous = now.replace(day=1) - timedelta(days=1)
    return _renewal(previous.year, previous.month, renewal_day), this_month


def credits_of(pool: ConnectionPool, now: datetime | None = None) -> list[ApiCredit]:
    now = now or datetime.now(UTC)
    with pool.connection() as connection:
        return [_credit(connection, stored, now) for stored in _stored_keys(connection) if stored.api_key is not None]


def _credit(connection: Connection, stored: StoredKey, now: datetime) -> ApiCredit:
    start, end = credit_cycle(stored.renewal_day, now)
    [(spent,)] = connection.execute(
        "SELECT coalesce(sum(usd), 0) FROM claude_api_spend WHERE account = %s AND day >= %s", (stored.account, start.date())
    ).fetchall()
    # A spend limit set in the Console ends with the calendar month; without credit, one more call is refused then
    refusal_counts_from = max(start, _renewal(now.year, now.month, 1))
    was_refused = stored.exhausted_at is not None and stored.exhausted_at >= refusal_counts_from
    return ApiCredit(
        account=stored.account,
        key_ending=stored.api_key.get_secret_value()[-_VISIBLE_ENDING:] if stored.api_key else "",
        monthly_usd=stored.monthly_usd,
        renewal_day=stored.renewal_day,
        spent_usd=spent,
        renews_at=end,
        is_exhausted=was_refused or spent >= stored.monthly_usd,
    )


def _stored_keys(connection: Connection) -> list[StoredKey]:
    rows = connection.execute(
        "SELECT account, api_key, monthly_usd, renewal_day, changed_at, exhausted_at FROM claude_api_keys ORDER BY account"
    ).fetchall()
    return [
        StoredKey(
            account=account, api_key=key, monthly_usd=monthly, renewal_day=day, changed_at=changed_at, exhausted_at=exhausted_at
        )
        for account, key, monthly, day, changed_at, exhausted_at in rows
    ]


def save_key(pool: ConnectionPool, account: str, key: SecretStr, monthly_usd: float, renewal_day: int) -> None:
    """Give *account* this key, replacing the one it had."""
    with pool.connection() as connection:
        connection.execute(
            "INSERT INTO claude_api_keys (account, api_key, monthly_usd, renewal_day, changed_at) VALUES (%s, %s, %s, %s, now())"
            " ON CONFLICT (account) DO UPDATE SET api_key = EXCLUDED.api_key, monthly_usd = EXCLUDED.monthly_usd,"
            " renewal_day = EXCLUDED.renewal_day, exhausted_at = NULL,"
            # Above the date of a change from a host whose clock is ahead
            " changed_at = greatest(EXCLUDED.changed_at, claude_api_keys.changed_at + interval '1 microsecond')",
            (account, key.get_secret_value(), monthly_usd, renewal_day),
        )


def remove_key(pool: ConnectionPool, account: str) -> None:
    """Forget the account's key, on every host."""
    with pool.connection() as connection:
        removed = connection.execute(
            "UPDATE claude_api_keys SET api_key = NULL, exhausted_at = NULL,"
            " changed_at = greatest(now(), changed_at + interval '1 microsecond') WHERE account = %s AND api_key IS NOT NULL",
            (account,),
        )
        if removed.rowcount == 0:
            raise KeyUnknown(f"{account} has no API key")


def key_to_spend(pool: ConnectionPool, first_account: str | None = None) -> SpendableKey | None:
    """A key with credit left, *first_account*'s if it has one; None when no credit is left anywhere."""
    now = datetime.now(UTC)
    with pool.connection() as connection:
        usable = [
            stored
            for stored in _stored_keys(connection)
            if stored.api_key is not None and not _credit(connection, stored, now).is_exhausted
        ]
    chosen = min(usable, key=lambda stored: stored.account != first_account, default=None)
    if chosen is None or chosen.api_key is None:
        return None
    return SpendableKey(account=chosen.account, key=chosen.api_key, saved_at=chosen.changed_at)


def record_spend(pool: ConnectionPool, account: str, usd: float) -> None:
    with pool.connection() as connection:
        connection.execute(
            "INSERT INTO claude_api_spend (account, host, day, usd)"
            " SELECT %s, id, (now() AT TIME ZONE 'UTC')::date, %s FROM usage_feed"
            " ON CONFLICT (account, host, day) DO UPDATE SET usd = claude_api_spend.usd + EXCLUDED.usd",
            (account, usd),
        )


def mark_exhausted(pool: ConnectionPool, account: str, saved_at: datetime) -> None:
    """Anthropic refused the key saved at *saved_at*: leave it alone until that may have changed.

    A key that replaced it meanwhile stays usable.
    """
    with pool.connection() as connection:
        connection.execute(
            "UPDATE claude_api_keys SET exhausted_at = now() WHERE account = %s AND changed_at = %s", (account, saved_at)
        )


def note_finding(pool: ConnectionPool, used_up_until: datetime | None) -> None:
    """Tell every host what the one that may switch accounts found."""
    with pool.connection() as connection:
        connection.execute(
            "UPDATE claude_limit_look SET all_used_up_until = %s,"
            " found_at = greatest(now(), found_at + interval '1 microsecond')",
            (used_up_until,),
        )


def _read_finding(connection: Connection) -> Finding | None:
    rows = connection.execute(
        "SELECT found_at, all_used_up_until FROM claude_limit_look WHERE found_at > '-infinity'"
    ).fetchall()
    return Finding(found_at=rows[0][0], used_up_until=rows[0][1]) if rows else None


def finding(pool: ConnectionPool) -> Finding | None:
    with pool.connection() as connection:
        return _read_finding(connection)


def all_used_up_until(pool: ConnectionPool) -> datetime | None:
    """Until when all accounts are used up, as the host that may switch them last found; None while one may have room."""
    with pool.connection() as connection:
        found = _read_finding(connection)
    if found is None or found.used_up_until is None or found.used_up_until <= datetime.now(UTC):
        return None
    return found.used_up_until


def held(pool: ConnectionPool) -> dict[str, HeldKey]:
    """The keys this host holds by account, removed ones too, without the keys themselves."""
    with pool.connection() as connection:
        return {
            stored.account: HeldKey(changed_at=stored.changed_at, exhausted_at=stored.exhausted_at)
            for stored in _stored_keys(connection)
        }


def _is_newer(ours: StoredKey, theirs: HeldKey | None) -> bool:
    if theirs is None or ours.changed_at != theirs.changed_at:
        return theirs is None or ours.changed_at > theirs.changed_at
    return ours.exhausted_at is not None and (theirs.exhausted_at is None or ours.exhausted_at > theirs.exhausted_at)


def newer_than(pool: ConnectionPool, theirs: dict[str, HeldKey]) -> Exchange:
    """The keys this host has newer than *theirs*, and all spending a credit month can still count."""
    with pool.connection() as connection:
        spend = connection.execute(
            "SELECT account, host, day, usd FROM claude_api_spend WHERE day >= (now() AT TIME ZONE 'UTC')::date - %s",
            (_SPEND_EXCHANGED_DAYS,),
        ).fetchall()
        return Exchange(
            keys=[stored for stored in _stored_keys(connection) if _is_newer(stored, theirs.get(stored.account))],
            spend=[DaySpend(account=account, host=host, day=day, usd=usd) for account, host, day, usd in spend],
            finding=_read_finding(connection),
        )


def take_over(pool: ConnectionPool, incoming: Exchange) -> None:
    """Keep what is newer in *incoming*."""
    with pool.connection() as connection, connection.transaction():
        for stored in incoming.keys:
            connection.execute(
                "INSERT INTO claude_api_keys AS mine (account, api_key, monthly_usd, renewal_day, changed_at, exhausted_at)"
                " VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (account) DO UPDATE SET api_key = EXCLUDED.api_key,"
                " monthly_usd = EXCLUDED.monthly_usd, renewal_day = EXCLUDED.renewal_day, changed_at = EXCLUDED.changed_at,"
                " exhausted_at = CASE WHEN mine.changed_at = EXCLUDED.changed_at"
                "  THEN greatest(mine.exhausted_at, EXCLUDED.exhausted_at) ELSE EXCLUDED.exhausted_at END"
                " WHERE EXCLUDED.changed_at >= mine.changed_at",
                (
                    stored.account,
                    stored.api_key.get_secret_value() if stored.api_key else None,
                    stored.monthly_usd,
                    stored.renewal_day,
                    stored.changed_at,
                    stored.exhausted_at,
                ),
            )
        # In one order, else two exchanges at once could block each other for good
        for spent in sorted(incoming.spend, key=lambda spent: (spent.account, spent.host, spent.day)):
            connection.execute(
                "INSERT INTO claude_api_spend AS mine (account, host, day, usd) VALUES (%s, %s, %s, %s)"
                " ON CONFLICT (account, host, day) DO UPDATE SET usd = EXCLUDED.usd WHERE mine.usd < EXCLUDED.usd",
                (spent.account, spent.host, spent.day, spent.usd),
            )
        if incoming.finding is not None:
            _take_finding(connection, incoming.finding)


def _take_finding(connection: Connection, heard: Finding) -> None:
    connection.execute(
        "UPDATE claude_limit_look SET found_at = %(found_at)s, all_used_up_until = %(until)s WHERE found_at < %(found_at)s",
        {"found_at": heard.found_at, "until": heard.used_up_until},
    )


async def _ask(client: httpx.AsyncClient, pool: ConnectionPool, address: str, body: bytes) -> None:
    """Take over what the host at *address* has newer."""
    try:
        answer = await client.post(
            f"https://{address}/api/machines/claude-api-keys", content=body, headers={"Content-Type": "application/json"}
        )
        answer.raise_for_status()
        newer = Exchange.model_validate_json(answer.content)
    except (httpx.HTTPError, ValidationError) as error:
        # The type alone: a message could quote the answer
        log.info("%s did not tell its Claude API keys: %s", address, type(error).__name__)
        return
    await asyncio.to_thread(take_over, pool, newer)


async def ask_other_hosts(pool: ConnectionPool) -> bool:
    """Have the host that may switch accounts look now and take over its finding; whether it answered."""

    async def ask(client: httpx.AsyncClient, address: str) -> Finding | None:
        try:
            answer = await client.post(f"https://{address}/api/machines/claude-limit")
            answer.raise_for_status()
            return None if answer.content == b"null" else Finding.model_validate_json(answer.content)
        except (httpx.HTTPError, ValidationError) as error:
            log.info("%s did not look at the Claude limit: %s", address, type(error).__name__)
            return None

    try:
        addresses = await machines.other_host_addresses()
    except machines.MachinesFileInvalid as error:
        log.warning("No other host can be asked about the Claude limit: %s", error)
        return False
    # Longer than the other host takes at most
    async with httpx.AsyncClient(timeout=OTHER_HOST_SECONDS + 2) as client:
        answers = await asyncio.gather(*(ask(client, address) for address in addresses))
    heard = [answer for answer in answers if answer is not None]

    def take() -> None:
        with pool.connection() as connection:
            for each in heard:
                _take_finding(connection, each)

    await asyncio.to_thread(take)
    return bool(heard)


async def sync_forever(pool: ConnectionPool) -> None:
    """Keep the keys and what they paid for the same on every host."""
    async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as client:

        async def look() -> None:
            hosts = await machines.other_host_addresses()
            if hosts:
                body = _HELD.dump_json(await asyncio.to_thread(held, pool))
                await asyncio.gather(*(_ask(client, pool, address, body) for address in hosts))

        await background.repeat(look, _SYNC_SECONDS, "The Claude API keys could not be exchanged")
