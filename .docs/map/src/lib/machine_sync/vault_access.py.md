# `src/lib/machine_sync/vault_access.py`

Which secrets and passkeys of the owner's password managers agents may use, the same on every host.

## Directory

- [`src/lib/machine_sync/`](../machine_sync.md)

## Imports

- [`src/lib/foundation/background.py`](../foundation/background.py.md)
- [`src/lib/machine_sync/machines.py`](machines.py.md)

## Imported by

- [`src/backend/routes/machines.py`](../../backend/routes/machines.py.md)
- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/backend/routes/vault_access.py`](../../backend/routes/vault_access.py.md)
- [`src/backend/server.py`](../../backend/server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`HeldEntry`](#interface-HeldEntry) | class | ×0 | ×0 | What a host tells of an entry when it asks another one. | `src/lib/machine_sync/vault_access.py:47-52` |
| [`Kind`](#interface-Kind) | constant | ×0 | ×0 |  | `src/lib/machine_sync/vault_access.py:27` |
| [`StoredEntry`](#interface-StoredEntry) | class | ×0 | ×0 | An entry on its way to another host; `reference` is None once removed. | `src/lib/machine_sync/vault_access.py:37-44` |
| [`VaultEntry`](#interface-VaultEntry) | class | ×0 | ×0 |  | `src/lib/machine_sync/vault_access.py:30-34` |
| [`VaultEntryUnknown`](#interface-VaultEntryUnknown) | class | ×0 | ×0 |  | `src/lib/machine_sync/vault_access.py:59-60` |
| [`entries`](#interface-entries) | function | ×0 | ×0 |  | `src/lib/machine_sync/vault_access.py:73-79` |
| [`held`](#interface-held) | function | ×0 | ×0 | The entries this host holds, removed ones too. | `src/lib/machine_sync/vault_access.py:135-138` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/lib/machine_sync/vault_access.py:22` |
| [`newer_than`](#interface-newer_than) | function | ×0 | ×0 |  | `src/lib/machine_sync/vault_access.py:141-149` |
| [`passkey_for_host`](#interface-passkey_for_host) | function | ×0 | ×0 | The passkey a page on *host* can use: its site is the host or a parent domain, the closest one first. | `src/lib/machine_sync/vault_access.py:87-92` |
| [`remove`](#interface-remove) | function | ×0 | ×0 | Take the entry from agents on every host; what it refers to stays in the password manager. | `src/lib/machine_sync/vault_access.py:118-127` |
| [`save`](#interface-save) | function | ×0 | ×0 |  | `src/lib/machine_sync/vault_access.py:95-104` |
| [`secret_references`](#interface-secret_references) | function | ×0 | ×0 | The secrets agents may use by name without asking. | `src/lib/machine_sync/vault_access.py:82-84` |
| [`set_always_allowed`](#interface-set_always_allowed) | function | ×0 | ×0 |  | `src/lib/machine_sync/vault_access.py:107-115` |
| [`sync_forever`](#interface-sync_forever) | function | ×0 | ×0 |  | `src/lib/machine_sync/vault_access.py:184-193` |
| [`take_over`](#interface-take_over) | function | ×0 | ×0 | Keep what is newer in *incoming*. | `src/lib/machine_sync/vault_access.py:152-162` |

<a id="interface-HeldEntry"></a>

**`HeldEntry`** · `src/lib/machine_sync/vault_access.py:47-52` · class · ×0 files · ×0 uses

```python
class HeldEntry(BaseModel)
```

What a host tells of an entry when it asks another one.

<a id="interface-Kind"></a>

**`Kind`** · `src/lib/machine_sync/vault_access.py:27` · constant · ×0 files · ×0 uses

```python
Kind
```

<a id="interface-StoredEntry"></a>

**`StoredEntry`** · `src/lib/machine_sync/vault_access.py:37-44` · class · ×0 files · ×0 uses

```python
class StoredEntry(BaseModel)
```

An entry on its way to another host; `reference` is None once removed.

<a id="interface-VaultEntry"></a>

**`VaultEntry`** · `src/lib/machine_sync/vault_access.py:30-34` · class · ×0 files · ×0 uses

```python
class VaultEntry(BaseModel)
```

<a id="interface-VaultEntryUnknown"></a>

**`VaultEntryUnknown`** · `src/lib/machine_sync/vault_access.py:59-60` · class · ×0 files · ×0 uses

```python
class VaultEntryUnknown(LookupError)
```

<a id="interface-entries"></a>

**`entries`** · `src/lib/machine_sync/vault_access.py:73-79` · function · ×0 files · ×0 uses

```python
def entries(pool: ConnectionPool) -> list[VaultEntry]
```

<a id="interface-held"></a>

**`held`** · `src/lib/machine_sync/vault_access.py:135-138` · function · ×0 files · ×0 uses

```python
def held(pool: ConnectionPool) -> list[HeldEntry]
```

The entries this host holds, removed ones too.

<a id="interface-log"></a>

**`log`** · `src/lib/machine_sync/vault_access.py:22` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-newer_than"></a>

**`newer_than`** · `src/lib/machine_sync/vault_access.py:141-149` · function · ×0 files · ×0 uses

```python
def newer_than(pool: ConnectionPool, theirs: list[HeldEntry]) -> list[StoredEntry]
```

<a id="interface-passkey_for_host"></a>

**`passkey_for_host`** · `src/lib/machine_sync/vault_access.py:87-92` · function · ×0 files · ×0 uses

```python
def passkey_for_host(pool: ConnectionPool, host: str) -> VaultEntry | None
```

The passkey a page on *host* can use: its site is the host or a parent domain, the closest one first.

<a id="interface-remove"></a>

**`remove`** · `src/lib/machine_sync/vault_access.py:118-127` · function · ×0 files · ×0 uses

```python
def remove(pool: ConnectionPool, kind: Kind, name: str) -> None
```

Take the entry from agents on every host; what it refers to stays in the password manager.

<a id="interface-save"></a>

**`save`** · `src/lib/machine_sync/vault_access.py:95-104` · function · ×0 files · ×0 uses

```python
def save(pool: ConnectionPool, entry: VaultEntry) -> None
```

<a id="interface-secret_references"></a>

**`secret_references`** · `src/lib/machine_sync/vault_access.py:82-84` · function · ×0 files · ×0 uses

```python
def secret_references(pool: ConnectionPool) -> dict[str, str]
```

The secrets agents may use by name without asking.

<a id="interface-set_always_allowed"></a>

**`set_always_allowed`** · `src/lib/machine_sync/vault_access.py:107-115` · function · ×0 files · ×0 uses

```python
def set_always_allowed(pool: ConnectionPool, kind: Kind, name: str, is_always_allowed: bool) -> None
```

<a id="interface-sync_forever"></a>

**`sync_forever`** · `src/lib/machine_sync/vault_access.py:184-193` · function · ×0 files · ×0 uses

```python
async def sync_forever(pool: ConnectionPool) -> None
```

<a id="interface-take_over"></a>

**`take_over`** · `src/lib/machine_sync/vault_access.py:152-162` · function · ×0 files · ×0 uses

```python
def take_over(pool: ConnectionPool, incoming: list[StoredEntry]) -> None
```

Keep what is newer in *incoming*.
