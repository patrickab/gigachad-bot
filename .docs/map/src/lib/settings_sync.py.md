# `src/lib/settings_sync.py`

The user's selections, kept the same on every host of the network: settings, model catalog and defaults, system prompts.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/config.py`](../config.py.md)
- [`src/lib/changes.py`](changes.py.md)
- [`src/lib/data_store.py`](data_store.py.md)
- [`src/lib/identity_store.py`](identity_store.py.md)
- [`src/lib/machines.py`](machines.py.md)
- [`src/lib/model_provider_store.py`](model_provider_store.py.md)
- [`src/lib/postgres_data_store.py`](postgres_data_store.py.md)
- [`src/lib/storage_namespace.py`](storage_namespace.py.md)
- [`src/lib/user_settings.py`](user_settings.py.md)

## Imported by

- [`src/backend/routes/config.py`](../backend/routes/config.py.md)
- [`src/backend/server.py`](../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SettingChange`](#interface-SettingChange) | class | ×1 | ×2 | A value and when it was chosen; `value` is None once it was removed, a document's value is its text. | `src/lib/settings_sync.py:79-83` |
| [`receive`](#interface-receive) | function | ×1 | ×1 | Take over what another host has newer, return what this one has newer. | `src/lib/settings_sync.py:283-289` |
| [`Changes`](#interface-Changes) | constant | ×0 | ×0 |  | `src/lib/settings_sync.py:86` |
| [`EXCHANGE_SECONDS`](#interface-EXCHANGE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/settings_sync.py:61` |
| [`LOOK_SECONDS`](#interface-LOOK_SECONDS) | constant | ×0 | ×0 |  | `src/lib/settings_sync.py:59` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/settings_sync.py:57` |
| [`start`](#interface-start) | function | ×0 | ×0 | Keep the settings in step with the other hosts for the backend's lifetime. Production only: they are its peers. | `src/lib/settings_sync.py:340-342` |
| [`stop`](#interface-stop) | function | ×0 | ×0 |  | `src/lib/settings_sync.py:345-349` |
| [`take_stock`](#interface-take_stock) | function | ×0 | ×0 | Everything this host holds, removed names included. Dates what changed since the last look. | `src/lib/settings_sync.py:123-190` |

<a id="interface-SettingChange"></a>

**`SettingChange`** · `src/lib/settings_sync.py:79-83` · class · ×1 files · ×2 uses

```python
class SettingChange(BaseModel)
```

A value and when it was chosen; `value` is None once it was removed, a document's value is its text.

<a id="interface-receive"></a>

**`receive`** · `src/lib/settings_sync.py:283-289` · function · ×1 files · ×1 uses

```python
def receive(pool: ConnectionPool, user_id: UUID, incoming: Changes) -> Changes
```

Take over what another host has newer, return what this one has newer.

<a id="interface-Changes"></a>

**`Changes`** · `src/lib/settings_sync.py:86` · constant · ×0 files · ×0 uses

```python
Changes
```

<a id="interface-EXCHANGE_SECONDS"></a>

**`EXCHANGE_SECONDS`** · `src/lib/settings_sync.py:61` · constant · ×0 files · ×0 uses

```python
EXCHANGE_SECONDS
```

<a id="interface-LOOK_SECONDS"></a>

**`LOOK_SECONDS`** · `src/lib/settings_sync.py:59` · constant · ×0 files · ×0 uses

```python
LOOK_SECONDS
```

<a id="interface-log"></a>

**`log`** · `src/lib/settings_sync.py:57` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-start"></a>

**`start`** · `src/lib/settings_sync.py:340-342` · function · ×0 files · ×0 uses

```python
def start(pool: ConnectionPool) -> None
```

Keep the settings in step with the other hosts for the backend's lifetime. Production only: they are its peers.

<a id="interface-stop"></a>

**`stop`** · `src/lib/settings_sync.py:345-349` · function · ×0 files · ×0 uses

```python
async def stop() -> None
```

<a id="interface-take_stock"></a>

**`take_stock`** · `src/lib/settings_sync.py:123-190` · function · ×0 files · ×0 uses

```python
def take_stock(pool: ConnectionPool, user_id: UUID) -> dict[str, _Held]
```

Everything this host holds, removed names included. Dates what changed since the last look.
