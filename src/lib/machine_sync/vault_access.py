"""Which secrets and passkeys of the owner's password managers agents may use, the same on every host.

Holds references into Bitwarden and 1Password, never a secret: each host fetches it with its own CLI login.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Literal

import httpx
from pydantic import AwareDatetime, BaseModel, TypeAdapter, ValidationError

from lib.foundation import background
from lib.machine_sync import machines

if TYPE_CHECKING:
    from psycopg import Connection
    from psycopg_pool import ConnectionPool

log = logging.getLogger(__name__)

_SYNC_SECONDS = 30
_TIMEOUT_SECONDS = 10

Kind = Literal["secret", "passkey"]


class VaultEntry(BaseModel):
    kind: Kind
    name: str
    reference: str
    is_always_allowed: bool


class StoredEntry(BaseModel):
    """An entry on its way to another host; `reference` is None once removed."""

    kind: Kind
    name: str
    reference: str | None
    is_always_allowed: bool
    changed_at: AwareDatetime


class HeldEntry(BaseModel):
    """What a host tells of an entry when it asks another one."""

    kind: Kind
    name: str
    changed_at: AwareDatetime


_HELD = TypeAdapter(list[HeldEntry])
_NEWER = TypeAdapter(list[StoredEntry])


class VaultEntryUnknown(LookupError):
    pass


def _stored(connection: Connection) -> list[StoredEntry]:
    rows = connection.execute(
        "SELECT kind, name, reference, is_always_allowed, changed_at FROM vault_access ORDER BY kind, name"
    ).fetchall()
    return [
        StoredEntry(kind=kind, name=name, reference=reference, is_always_allowed=is_always_allowed, changed_at=changed_at)
        for kind, name, reference, is_always_allowed, changed_at in rows
    ]


def entries(pool: ConnectionPool) -> list[VaultEntry]:
    with pool.connection() as connection:
        return [
            VaultEntry(kind=stored.kind, name=stored.name, reference=stored.reference, is_always_allowed=stored.is_always_allowed)
            for stored in _stored(connection)
            if stored.reference is not None
        ]


def secret_references(pool: ConnectionPool) -> dict[str, str]:
    """The secrets agents may use by name without asking."""
    return {entry.name: entry.reference for entry in entries(pool) if entry.kind == "secret" and entry.is_always_allowed}


def passkey_for_host(pool: ConnectionPool, host: str) -> VaultEntry | None:
    """The passkey a page on *host* can use: its site is the host or a parent domain, the closest one first."""
    matching = [
        entry for entry in entries(pool) if entry.kind == "passkey" and (host == entry.name or host.endswith(f".{entry.name}"))
    ]
    return max(matching, key=lambda entry: len(entry.name), default=None)


def save(pool: ConnectionPool, entry: VaultEntry) -> None:
    with pool.connection() as connection:
        connection.execute(
            "INSERT INTO vault_access (kind, name, reference, is_always_allowed, changed_at) VALUES (%s, %s, %s, %s, now())"
            " ON CONFLICT (kind, name) DO UPDATE SET reference = EXCLUDED.reference,"
            " is_always_allowed = EXCLUDED.is_always_allowed,"
            # Above the date of a change from a host whose clock is ahead
            " changed_at = greatest(EXCLUDED.changed_at, vault_access.changed_at + interval '1 microsecond')",
            (entry.kind, entry.name, entry.reference, entry.is_always_allowed),
        )


def set_always_allowed(pool: ConnectionPool, kind: Kind, name: str, is_always_allowed: bool) -> None:
    with pool.connection() as connection:
        changed = connection.execute(
            "UPDATE vault_access SET is_always_allowed = %s,"
            " changed_at = greatest(now(), changed_at + interval '1 microsecond')"
            " WHERE kind = %s AND name = %s AND reference IS NOT NULL",
            (is_always_allowed, kind, name),
        )
    _require_changed(changed.rowcount, kind, name)


def remove(pool: ConnectionPool, kind: Kind, name: str) -> None:
    """Take the entry from agents on every host; what it refers to stays in the password manager."""
    with pool.connection() as connection:
        changed = connection.execute(
            "UPDATE vault_access SET reference = NULL, is_always_allowed = false,"
            " changed_at = greatest(now(), changed_at + interval '1 microsecond')"
            " WHERE kind = %s AND name = %s AND reference IS NOT NULL",
            (kind, name),
        )
    _require_changed(changed.rowcount, kind, name)


def _require_changed(row_count: int, kind: Kind, name: str) -> None:
    if row_count == 0:
        raise VaultEntryUnknown(f"Agents have no {kind} {name}")


def held(pool: ConnectionPool) -> list[HeldEntry]:
    """The entries this host holds, removed ones too."""
    with pool.connection() as connection:
        return [HeldEntry(kind=each.kind, name=each.name, changed_at=each.changed_at) for each in _stored(connection)]


def newer_than(pool: ConnectionPool, theirs: list[HeldEntry]) -> list[StoredEntry]:
    changed_at = {(each.kind, each.name): each.changed_at for each in theirs}
    with pool.connection() as connection:
        ours = _stored(connection)
    return [
        each
        for each in ours
        if (each.kind, each.name) not in changed_at or each.changed_at > changed_at[each.kind, each.name]
    ]


def take_over(pool: ConnectionPool, incoming: list[StoredEntry]) -> None:
    """Keep what is newer in *incoming*."""
    with pool.connection() as connection, connection.transaction():
        for each in incoming:
            connection.execute(
                "INSERT INTO vault_access AS mine (kind, name, reference, is_always_allowed, changed_at)"
                " VALUES (%s, %s, %s, %s, %s) ON CONFLICT (kind, name) DO UPDATE SET reference = EXCLUDED.reference,"
                " is_always_allowed = EXCLUDED.is_always_allowed, changed_at = EXCLUDED.changed_at"
                " WHERE EXCLUDED.changed_at > mine.changed_at",
                (each.kind, each.name, each.reference, each.is_always_allowed, each.changed_at),
            )


_failures = background.FailureLog(log, "%s did not tell what agents may use of the vaults: %s")


async def _ask(client: httpx.AsyncClient, pool: ConnectionPool, address: str, body: bytes) -> None:
    """Take over what the host at *address* has newer."""
    # Entries travel only in answers: a machine that merely looks like a host gets none it did not already name
    try:
        answer = await client.post(
            f"https://{address}/api/machines/vault-access", content=body, headers={"Content-Type": "application/json"}
        )
        answer.raise_for_status()
        newer = _NEWER.validate_json(answer.content)
    except (httpx.HTTPError, ValidationError) as error:
        _failures.failed(address, type(error).__name__)
        return
    _failures.succeeded(address)
    await asyncio.to_thread(take_over, pool, newer)


async def sync_forever(pool: ConnectionPool) -> None:
    async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as client:

        async def look() -> None:
            hosts = await machines.other_host_addresses()
            if hosts:
                body = _HELD.dump_json(await asyncio.to_thread(held, pool))
                await asyncio.gather(*(_ask(client, pool, address, body) for address in hosts))

        await background.repeat(look, _SYNC_SECONDS, "What agents may use of the vaults could not be exchanged")
