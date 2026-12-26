"""The user's selections, kept the same on every host of the network: settings, model catalog and defaults, system prompts.

- Consumes `users.settings`, the documents under `model/` and `prompt/` and the hosts of `lib.machine_sync.machines`; provides
  `receive` for `POST /api/settings/sync` and the background job `sync_forever(pool)`
- One exchange serves both directions: a host sends all it has, the other keeps what is newer and answers with what it has newer
- The newest change of a name wins, a removal included. The stores know nothing of this: `take_stock` compares the values with
  the digests of the last look (`setting_changes`) and dates what differs
- A new host fills itself with shipped defaults. They are dated to 1970, so they never win over a choice of the user. So are
  the settings a host has at its first look: nobody knows when they were chosen, any later change wins over them
- Looks and exchanges of one user run one at a time (`_lock`), whichever worker or request does them
- Names or values this version does not know are left alone, so hosts may run different versions
- Keys, logins, mounted folders and everything per device stay on their host
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import cache
import hashlib
import json
import logging
import time
from typing import TYPE_CHECKING, Any

import httpx
from psycopg.types.json import Jsonb
from pydantic import AwareDatetime, BaseModel, TypeAdapter, ValidationError
import yaml

import config
from lib.foundation import background
from lib.machine_sync import machines
from lib.model_access.model_provider_store import (
    DEFAULT_MODEL_DEFAULTS,
    DEFAULT_PROVIDERS,
    MODEL_DEFAULTS_FILE,
    MODEL_PROVIDERS_FILE,
    MODEL_TAB_ORDER_FILE,
    is_valid_document,
)
from lib.storage.changes import UserScope
from lib.storage.data_store import ABSENT, InvalidStorageKey, StorageConflictError, validate_key
from lib.storage.identity_store import resolve_user
from lib.storage.postgres_data_store import PostgresDataStore
from lib.storage.storage_namespace import MODEL, PROMPT
from lib.storage.user_settings import UserSettings

if TYPE_CHECKING:
    from uuid import UUID

    from psycopg import Connection
    from psycopg_pool import ConnectionPool

    from lib.storage.data_store import Revision

log = logging.getLogger(__name__)

LOOK_SECONDS = 5
# Also without a change here: a host that was off is asked again
EXCHANGE_SECONDS = 60
_TIMEOUT_SECONDS = 15

_SETTING = "settings/"
_PROVIDERS = f"{MODEL}/{MODEL_PROVIDERS_FILE}"
_DEFAULTS = f"{MODEL}/{MODEL_DEFAULTS_FILE}"
_MODEL_KEYS = (_PROVIDERS, _DEFAULTS, f"{MODEL}/{MODEL_TAB_ORDER_FILE}")

# Dates of what nobody changed since it was seeded, each winning over the one before
_SHIPPED = datetime(1970, 1, 1, tzinfo=UTC)
_SHIPPED_REMOVED = _SHIPPED + timedelta(seconds=1)
_SEEDED_OTHERWISE = _SHIPPED + timedelta(seconds=2)
_BEFORE_FIRST_LOOK = _SHIPPED + timedelta(seconds=3)

# The row that says this host has looked before: a user without any setting leaves no other
_LOOKED = ""


class SettingChange(BaseModel):
    """A value and when it was chosen; `value` is None once it was removed, a document's value is its text."""

    value: Any = None
    changed_at: AwareDatetime


Changes = dict[str, SettingChange]
_CHANGES = TypeAdapter(Changes)


@dataclass(frozen=True)
class _Held:
    """What this host holds of one name; `revision` is the document's, ABSENT for a missing one."""

    change: SettingChange
    revision: Revision


def _digest(value: object) -> str | None:
    return None if value is None else hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _rank(change: SettingChange) -> tuple[datetime, str]:
    """The higher one wins; the digest decides between equal dates, so both hosts pick the same."""
    return change.changed_at, _digest(change.value) or ""


@cache
def _shipped_documents() -> dict[str, str]:
    source = config.TEMPLATES / "prompts"
    prompts = {f"{PROMPT}/{path.relative_to(source).as_posix()}": path.read_text() for path in source.rglob("*") if path.is_file()}
    return {
        **prompts,
        _PROVIDERS: yaml.safe_dump(DEFAULT_PROVIDERS, sort_keys=False, allow_unicode=True),
        _DEFAULTS: yaml.safe_dump(dict(DEFAULT_MODEL_DEFAULTS), sort_keys=False),
    }


def _lock(connection: Connection, user_id: UUID) -> None:
    """Hold the user's looks and exchanges of every worker off until the transaction ends."""
    connection.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (f"settings-sync {user_id}",))


def take_stock(pool: ConnectionPool, user_id: UUID) -> dict[str, _Held]:
    """Everything this host holds, removed names included. Dates what changed since the last look."""
    shipped = _shipped_documents()
    now = datetime.now(UTC)
    with pool.connection() as connection, connection.transaction():
        _lock(connection, user_id)
        [(settings,)] = connection.execute("SELECT settings FROM users WHERE id = %s", (user_id,)).fetchall()
        documents = connection.execute(
            "SELECT key, content, version, updated_at FROM documents"
            " WHERE user_id = %s AND NOT is_dir AND (key = ANY(%s) OR key LIKE %s)",
            (user_id, list(_MODEL_KEYS), f"{PROMPT}/%"),
        ).fetchall()
        seen = {
            name: (digest, changed_at)
            for name, digest, changed_at in connection.execute(
                "SELECT name, digest, changed_at FROM setting_changes WHERE user_id = %s", (user_id,)
            )
        }

        is_first_look = seen.pop(_LOOKED, None) is None
        if is_first_look:
            _remember(connection, user_id, _LOOKED, SettingChange(changed_at=now))
            settings_first_seen = _BEFORE_FIRST_LOOK
        else:
            settings_first_seen = now

        stock: dict[str, _Held] = {}

        def hold(name: str, value: object, first_seen: datetime, changed: datetime, revision: Revision = ABSENT) -> None:
            digest, date = seen.get(name, (None, first_seen))
            if name in seen and digest != _digest(value):
                # The store resets defaults that do not fit this version by itself: no choice of the user
                is_reset = name == _DEFAULTS and value == shipped[_DEFAULTS]
                # Above the replaced value's date, which another host's clock may have set ahead of this one's
                date = _SHIPPED if is_reset else max(changed, date + timedelta(microseconds=1))
            stock[name] = _Held(SettingChange(value=value, changed_at=date), revision)

        for name, value in settings.items():
            if value is not None and _is_known(f"{_SETTING}{name}", value):
                hold(f"{_SETTING}{name}", value, settings_first_seen, now)
        for key, content, version, updated_at in documents:
            try:
                text = bytes(content).decode()
            except UnicodeDecodeError:
                continue
            first_seen = updated_at
            if text == shipped.get(key):
                first_seen = _SHIPPED
            elif version == 1 and key in shipped:
                first_seen = _SEEDED_OTHERWISE
            hold(key, text, first_seen, updated_at, PostgresDataStore.revision(version))
        for name in seen.keys() - stock.keys():
            setting = name.removeprefix(_SETTING)
            # A setting of another version is not removed: this one only does not read it
            if name.startswith(_SETTING) and (setting not in UserSettings.model_fields or settings.get(setting) is not None):
                continue
            hold(name, None, now, now)
        # Seeding happens once: what is missing from a library filled before the first look was removed. Later removals are
        # found by their digest, and a library may then be half filled by an exchange under way
        if is_first_look and any(key.startswith(f"{PROMPT}/") for key, *_ in documents):
            for key in shipped.keys() - stock.keys():
                if key.startswith(f"{PROMPT}/"):
                    hold(key, None, _SHIPPED_REMOVED, now)

        for name, held in sorted(stock.items()):
            if seen.get(name) != (_digest(held.change.value), held.change.changed_at):
                _remember(connection, user_id, name, held.change)
    return stock


def _remember(connection: Connection, user_id: UUID, name: str, change: SettingChange) -> None:
    connection.execute(
        "INSERT INTO setting_changes (user_id, name, digest, changed_at) VALUES (%s, %s, %s, %s)"
        " ON CONFLICT (user_id, name) DO UPDATE SET digest = EXCLUDED.digest, changed_at = EXCLUDED.changed_at",
        (user_id, name, _digest(change.value), change.changed_at),
    )


def _is_known(name: str, value: object) -> bool:
    """Whether this version syncs *name* and could have stored *value* there."""
    if name.startswith(_SETTING):
        setting = name.removeprefix(_SETTING)
        if setting not in UserSettings.model_fields:
            return False
        try:
            UserSettings.model_validate({setting: value})
        except ValidationError:
            return False
        return True
    if name not in _MODEL_KEYS and not name.startswith(f"{PROMPT}/"):
        return False
    try:
        if validate_key(name) != name:
            return False
    except InvalidStorageKey:
        return False
    if value is None:
        return True
    return isinstance(value, str) and (name not in _MODEL_KEYS or is_valid_document(name.removeprefix(f"{MODEL}/"), value))


def _apply(pool: ConnectionPool, user_id: UUID, stock: dict[str, _Held], incoming: Changes) -> None:
    """Take over each incoming change newer than what *stock* holds. One the user changed meanwhile is left for the next exchange."""
    store = PostgresDataStore(UserScope(pool, user_id))
    for name, change in incoming.items():
        held = stock.get(name)
        if not _is_known(name, change.value) or (held is not None and _rank(held.change) >= _rank(change)):
            continue
        held_value = None if held is None else held.change.value
        # The value is stored on a connection of its own: a look in between would date it as a change made here
        with pool.connection() as connection, connection.transaction():
            _lock(connection, user_id)
            recorded = connection.execute(
                "SELECT digest, changed_at FROM setting_changes WHERE user_id = %s AND name = %s", (user_id, name)
            ).fetchone()
            if held is None and (unreadable := _unreadable_setting(connection, user_id, name)) is not None:
                # No look dates such a value: any change newer than its last known date replaces it
                if recorded is not None and recorded[1] >= change.changed_at:
                    continue
                held_value = unreadable
            elif recorded != (None if held is None else (_digest(held_value), held.change.changed_at)):
                continue
            if change.value != held_value:
                try:
                    if name.startswith(_SETTING):
                        _store_setting(pool, user_id, name.removeprefix(_SETTING), held_value, change.value)
                    else:
                        _store_document(store, name, ABSENT if held is None else held.revision, change.value)
                except StorageConflictError:
                    continue
            _remember(connection, user_id, name, change)


def _unreadable_setting(connection: Connection, user_id: UUID, name: str) -> object:
    """The stored value of the setting *name* when this version cannot read it, else None."""
    if not name.startswith(_SETTING):
        return None
    [(settings,)] = connection.execute("SELECT settings FROM users WHERE id = %s", (user_id,)).fetchall()
    value = settings.get(name.removeprefix(_SETTING))
    return None if value is None or _is_known(name, value) else value


def _store_setting(pool: ConnectionPool, user_id: UUID, name: str, held: object, value: object) -> None:
    with pool.connection() as connection, connection.transaction():
        [(settings,)] = connection.execute("SELECT settings FROM users WHERE id = %s FOR UPDATE", (user_id,)).fetchall()
        if settings.pop(name, None) != held:
            raise StorageConflictError(f"{name} changed meanwhile")
        if value is not None:
            settings[name] = value
        connection.execute("UPDATE users SET settings = %s WHERE id = %s", (Jsonb(settings), user_id))


def _store_document(store: PostgresDataStore, key: str, held: Revision, value: str | None) -> None:
    if value is None:
        store.apply([], [key], expected_deletes={key: held})
        return
    store.mkdir(key.rpartition("/")[0])
    store.write_bytes(key, value.encode(), expected=held)


def receive(pool: ConnectionPool, user_id: UUID, incoming: Changes) -> Changes:
    """Take over what another host has newer, return what this one has newer."""
    stock = take_stock(pool, user_id)
    _apply(pool, user_id, stock, incoming)
    return {
        name: held.change for name, held in stock.items() if name not in incoming or _rank(held.change) > _rank(incoming[name])
    }


_last_failures: dict[str, str] = {}
"""The message of each host whose last exchange failed."""


async def _exchange(client: httpx.AsyncClient, pool: ConnectionPool, user_id: UUID, address: str, stock: dict[str, _Held]) -> None:
    body = _CHANGES.dump_json({name: held.change for name, held in stock.items()})
    try:
        answer = await client.post(
            f"https://{address}/api/settings/sync", content=body, headers={"Content-Type": "application/json"}
        )
        answer.raise_for_status()
        newer = _CHANGES.validate_json(answer.content)
    except (httpx.HTTPError, ValidationError) as error:
        message = f"{type(error).__name__}: {error}"
        if _last_failures.get(address) != message:
            log.warning("The settings were not exchanged with %s: %s", address, message)
        _last_failures[address] = message
        return
    _last_failures.pop(address, None)
    await asyncio.to_thread(_apply, pool, user_id, stock, newer)


class _Sync:
    """The looks of one job, with what each remembers for the next."""

    def __init__(self, client: httpx.AsyncClient, pool: ConnectionPool) -> None:
        self._client = client
        self._pool = pool
        self._user_id: UUID | None = None
        self._exchanged: dict[str, tuple[datetime, str]] | None = None
        self._exchanged_at = 0.0

    async def look(self) -> None:
        """Take stock and exchange it when something changed or the last exchange is `EXCHANGE_SECONDS` ago."""
        if self._user_id is None and (login := await machines.tailnet_login()):
            # Created on a host the user never opened, so the first page there already has the settings
            self._user_id = await asyncio.to_thread(resolve_user, self._pool, login, None)
        user_id = self._user_id
        if user_id is None:
            return
        stock = await asyncio.to_thread(take_stock, self._pool, user_id)
        ranks = {name: _rank(held.change) for name, held in stock.items()}
        if ranks == self._exchanged and time.monotonic() - self._exchanged_at < EXCHANGE_SECONDS:
            return
        self._exchanged, self._exchanged_at = ranks, time.monotonic()
        hosts = await machines.other_host_addresses()
        await asyncio.gather(*(_exchange(self._client, self._pool, user_id, address, stock) for address in hosts))


async def sync_forever(pool: ConnectionPool) -> None:
    """Keep the settings in step with the other hosts. Production only: they are its peers."""
    async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as client:
        await background.repeat(
            _Sync(client, pool).look,
            LOOK_SECONDS,
            "The settings could not be synced with the other hosts",
            retry_seconds=EXCHANGE_SECONDS + LOOK_SECONDS,
        )
