# `src/lib/machine_sync/settings_sync.py`

Keeps a user's settings, model choices and system prompts the same on every host.

Consumes:
- User settings, the `model/` and `prompt/` documents and the other hosts' sync route

Provides:
- The exchange route's answer and the background sync; the newest change of a name wins
- A setting taken over from another host is entered in the user's change log, so open pages read it again

Invariants:
- Looks and exchanges of one user take turns across workers

## Directory

- [`src/lib/machine_sync/`](../machine_sync.md)

## Imports

- [`src/config.py`](../../config.py.md)
- [`src/lib/foundation/background.py`](../foundation/background.py.md)
- [`src/lib/machine_sync/machines.py`](machines.py.md)
- [`src/lib/model_access/model_provider_store.py`](../model_access/model_provider_store.py.md)
- [`src/lib/storage/changes.py`](../storage/changes.py.md)
- [`src/lib/storage/data_store.py`](../storage/data_store.py.md)
- [`src/lib/storage/identity_store.py`](../storage/identity_store.py.md)
- [`src/lib/storage/postgres_data_store.py`](../storage/postgres_data_store.py.md)
- [`src/lib/storage/storage_namespace.py`](../storage/storage_namespace.py.md)
- [`src/lib/storage/user_settings.py`](../storage/user_settings.py.md)

## Imported by

- [`src/backend/routes/config.py`](../../backend/routes/config.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SettingChange`](#interface-SettingChange) | class | ×1 | ×2 | A value and when it was chosen; `value` is None once it was removed, a document's value is its text. | `src/lib/machine_sync/settings_sync.py:71-75` |
| [`receive`](#interface-receive) | function | ×1 | ×1 | Take over what another host has newer, return what this one has newer. | `src/lib/machine_sync/settings_sync.py:273-279` |
| [`Changes`](#interface-Changes) | constant | ×0 | ×0 |  | `src/lib/machine_sync/settings_sync.py:78` |
| [`EXCHANGE_SECONDS`](#interface-EXCHANGE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/machine_sync/settings_sync.py:53` |
| [`LOOK_SECONDS`](#interface-LOOK_SECONDS) | constant | ×0 | ×0 |  | `src/lib/machine_sync/settings_sync.py:51` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/machine_sync/settings_sync.py:49` |
| [`sync_forever`](#interface-sync_forever) | function | ×0 | ×0 | Keep the settings in step with the other hosts. Production only: the other hosts are its peers. | `src/lib/machine_sync/settings_sync.py:317-325` |
| [`take_stock`](#interface-take_stock) | function | ×0 | ×0 | Everything this host holds, removed names included. Dates what changed since the last look. | `src/lib/machine_sync/settings_sync.py:115-180` |

<a id="interface-SettingChange"></a>

**`SettingChange`** · `src/lib/machine_sync/settings_sync.py:71-75` · class · ×1 files · ×2 uses

```python
class SettingChange(BaseModel)
```

A value and when it was chosen; `value` is None once it was removed, a document's value is its text.

<a id="interface-receive"></a>

**`receive`** · `src/lib/machine_sync/settings_sync.py:273-279` · function · ×1 files · ×1 uses

```python
def receive(pool: ConnectionPool, user_id: UUID, incoming: Changes) -> Changes
```

Take over what another host has newer, return what this one has newer.

<a id="interface-Changes"></a>

**`Changes`** · `src/lib/machine_sync/settings_sync.py:78` · constant · ×0 files · ×0 uses

```python
Changes
```

<a id="interface-EXCHANGE_SECONDS"></a>

**`EXCHANGE_SECONDS`** · `src/lib/machine_sync/settings_sync.py:53` · constant · ×0 files · ×0 uses

```python
EXCHANGE_SECONDS
```

<a id="interface-LOOK_SECONDS"></a>

**`LOOK_SECONDS`** · `src/lib/machine_sync/settings_sync.py:51` · constant · ×0 files · ×0 uses

```python
LOOK_SECONDS
```

<a id="interface-log"></a>

**`log`** · `src/lib/machine_sync/settings_sync.py:49` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-sync_forever"></a>

**`sync_forever`** · `src/lib/machine_sync/settings_sync.py:317-325` · function · ×0 files · ×0 uses

```python
async def sync_forever(pool: ConnectionPool) -> None
```

Keep the settings in step with the other hosts. Production only: the other hosts are its peers.

<a id="interface-take_stock"></a>

**`take_stock`** · `src/lib/machine_sync/settings_sync.py:115-180` · function · ×0 files · ×0 uses

```python
def take_stock(pool: ConnectionPool, user_id: UUID) -> dict[str, _Held]
```

Everything this host holds, removed names included. Dates what changed since the last look.
