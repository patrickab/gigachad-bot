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
- [`src/lib/machines.py`](../../lib/machines.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`get_hosts`](#interface-get_hosts) | function | ×0 | ×0 | The hosts the composer offers, each asked now whether gigachad answers there. | `src/backend/routes/machines.py:39-42` |
| [`get_machine_statuses`](#interface-get_machine_statuses) | function | ×0 | ×0 | Ask every machine now, which takes seconds when one does not answer. | `src/backend/routes/machines.py:31-35` |
| [`get_machines`](#interface-get_machines) | function | ×0 | ×0 |  | `src/backend/routes/machines.py:16-18` |
| [`put_machines`](#interface-put_machines) | function | ×0 | ×0 | Replace the whole list. | `src/backend/routes/machines.py:22-27` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/machines.py:12` |

<a id="interface-get_hosts"></a>

**`get_hosts`** · `src/backend/routes/machines.py:39-42` · function · ×0 files · ×0 uses

```python
async def get_hosts() -> list[HostChoice]
```

The hosts the composer offers, each asked now whether gigachad answers there.

<a id="interface-get_machine_statuses"></a>

**`get_machine_statuses`** · `src/backend/routes/machines.py:31-35` · function · ×0 files · ×0 uses

```python
async def get_machine_statuses() -> list[MachineStatus]
```

Ask every machine now, which takes seconds when one does not answer.

<a id="interface-get_machines"></a>

**`get_machines`** · `src/backend/routes/machines.py:16-18` · function · ×0 files · ×0 uses

```python
async def get_machines() -> list[Machine]
```

<a id="interface-put_machines"></a>

**`put_machines`** · `src/backend/routes/machines.py:22-27` · function · ×0 files · ×0 uses

```python
async def put_machines(body: list[Machine]) -> list[Machine]
```

Replace the whole list.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/machines.py:12` · constant · ×0 files · ×0 uses

```python
router
```
