# `src/backend/routes/machines.py`

HTTP API to list, replace and probe the machines whose compute agents may use, and to list switchable hosts.

Consumes:
- The machine library, which owns the list and the probes

Provides:
- `/api/machines`, only for logins with host access
- Replacing the whole list, refused with 409 when two entries are the same machine
- An unparsable machines file answered as 409

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/lib/machine_sync/login_sync.py`](../../lib/machine_sync/login_sync.py.md)
- [`src/lib/machine_sync/machines.py`](../../lib/machine_sync/machines.py.md)
- [`src/lib/storage/postgres_pool.py`](../../lib/storage/postgres_pool.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`get_hosts`](#interface-get_hosts) | function | ×0 | ×0 | The hosts the composer offers, each asked now whether gigachad answers there. | `src/backend/routes/machines.py:40-43` |
| [`get_machine_statuses`](#interface-get_machine_statuses) | function | ×0 | ×0 | Ask every machine now, which takes seconds when one does not answer. | `src/backend/routes/machines.py:32-36` |
| [`get_machines`](#interface-get_machines) | function | ×0 | ×0 |  | `src/backend/routes/machines.py:17-19` |
| [`post_logins`](#interface-post_logins) | function | ×0 | ×0 | Answer another host of the owner with the logins this one has newer (`lib.machine_sync.login_sync`). Holds secrets. | `src/backend/routes/machines.py:47-51` |
| [`put_machines`](#interface-put_machines) | function | ×0 | ×0 | Replace the whole list. | `src/backend/routes/machines.py:23-28` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/machines.py:13` |

<a id="interface-get_hosts"></a>

**`get_hosts`** · `src/backend/routes/machines.py:40-43` · function · ×0 files · ×0 uses

```python
async def get_hosts() -> list[HostChoice]
```

The hosts the composer offers, each asked now whether gigachad answers there.

<a id="interface-get_machine_statuses"></a>

**`get_machine_statuses`** · `src/backend/routes/machines.py:32-36` · function · ×0 files · ×0 uses

```python
async def get_machine_statuses() -> list[MachineStatus]
```

Ask every machine now, which takes seconds when one does not answer.

<a id="interface-get_machines"></a>

**`get_machines`** · `src/backend/routes/machines.py:17-19` · function · ×0 files · ×0 uses

```python
async def get_machines() -> list[Machine]
```

<a id="interface-post_logins"></a>

**`post_logins`** · `src/backend/routes/machines.py:47-51` · function · ×0 files · ×0 uses

```python
def post_logins(held: dict[str, login_sync.HeldLogin], response: Response) -> dict[str, login_sync.NewerLogin]
```

Answer another host of the owner with the logins this one has newer (`lib.machine_sync.login_sync`). Holds secrets.

<a id="interface-put_machines"></a>

**`put_machines`** · `src/backend/routes/machines.py:23-28` · function · ×0 files · ×0 uses

```python
async def put_machines(body: list[Machine]) -> list[Machine]
```

Replace the whole list.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/machines.py:13` · constant · ×0 files · ×0 uses

```python
router
```
