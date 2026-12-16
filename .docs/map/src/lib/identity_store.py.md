# `src/lib/identity_store.py`

Database users and browser devices behind a trusted login.

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/backend/identity.py`](../backend/identity.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`resolve_user`](#interface-resolve_user) | function | ×1 | ×1 | Return the user owning *login*, registering the user and *device_id* when new, reassigned or not seen recently. | `src/lib/identity_store.py:17-49` |
| [`DEVICE_SEEN_INTERVAL`](#interface-DEVICE_SEEN_INTERVAL) | constant | ×0 | ×0 |  | `src/lib/identity_store.py:14` |

<a id="interface-resolve_user"></a>

**`resolve_user`** · `src/lib/identity_store.py:17-49` · function · ×1 files · ×1 uses

```python
def resolve_user(pool: ConnectionPool, login: str, device_id: UUID | None) -> UUID
```

Return the user owning *login*, registering the user and *device_id* when new, reassigned or not seen recently.

<a id="interface-DEVICE_SEEN_INTERVAL"></a>

**`DEVICE_SEEN_INTERVAL`** · `src/lib/identity_store.py:14` · constant · ×0 files · ×0 uses

```python
DEVICE_SEEN_INTERVAL
```
