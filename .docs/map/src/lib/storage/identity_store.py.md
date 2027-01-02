# `src/lib/storage/identity_store.py`

Maps a trusted login name to its database user and keeps track of the user's devices, one per loaded page of the app.

A request that acts for a user needs that user's id. A login seen for the first time is registered as a user here, with no separate sign-up.

Consumes:
- A login name that was already authenticated; nothing is verified here
- The `users` table (keyed by `tailscale_login`) and the `devices` table

Provides:
- The user id for a login, creating user and device rows when needed
- Removal of the user's devices unseen for 7 days, whenever one of their devices is registered or refreshed

Invariants:
- A known login only reads when its device was seen within the last minute or the request names no device; after that minute, concurrent requests write until the first write is committed
- The device retention must exceed the longest request, whose change rows name its device (`changes.device_id` references `devices`)

Facts:
- The read-first path is deliberate: writing on every request made concurrent requests queue on the same user row
- A device id that belongs to another user is reassigned to the current login
- A removed device that shows up again is registered anew

## Directory

- [`src/lib/storage/`](../storage.md)

## Imported by

- [`factory/preview_seed.py`](../../../factory/preview_seed.py.md)
- [`src/backend/identity.py`](../../backend/identity.py.md)
- [`src/lib/machine_sync/settings_sync.py`](../machine_sync/settings_sync.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`resolve_user`](#interface-resolve_user) | function | ×3 | ×3 | The user owning *login*, registered with *device_id* when new. | `src/lib/storage/identity_store.py:18-55` |
| [`DEVICE_RETENTION`](#interface-DEVICE_RETENTION) | constant | ×0 | ×0 |  | `src/lib/storage/identity_store.py:15` |
| [`DEVICE_SEEN_INTERVAL`](#interface-DEVICE_SEEN_INTERVAL) | constant | ×0 | ×0 |  | `src/lib/storage/identity_store.py:13` |

<a id="interface-resolve_user"></a>

**`resolve_user`** · `src/lib/storage/identity_store.py:18-55` · function · ×3 files · ×3 uses

```python
def resolve_user(pool: ConnectionPool, login: str, device_id: UUID | None) -> UUID
```

The user owning *login*, registered with *device_id* when new.

Refreshes the device every `DEVICE_SEEN_INTERVAL` and then removes the user's devices unseen for `DEVICE_RETENTION`.

<a id="interface-DEVICE_RETENTION"></a>

**`DEVICE_RETENTION`** · `src/lib/storage/identity_store.py:15` · constant · ×0 files · ×0 uses

```python
DEVICE_RETENTION
```

<a id="interface-DEVICE_SEEN_INTERVAL"></a>

**`DEVICE_SEEN_INTERVAL`** · `src/lib/storage/identity_store.py:13` · constant · ×0 files · ×0 uses

```python
DEVICE_SEEN_INTERVAL
```
