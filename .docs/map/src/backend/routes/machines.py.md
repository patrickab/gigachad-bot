# `src/backend/routes/machines.py`

HTTP API of the user's machines and hosts: list and probe them for the UI, and answer what other hosts ask of this one.

The settings edit the list of machines whose compute agents may use. The user's other hosts call the same routes to fetch newer logins and Claude API keys and to have the Claude accounts checked.

Consumes:
- The machine library, which owns the list and the probes
- The login sync, Claude API key and Claude account libraries, for what another host asks

Provides:
- `/api/machines`, only for logins with host access
- Replacing the whole list, refused with 409 when two entries are the same machine
- An unparsable machines file answered as 409
- To another host: the logins and Claude API keys this one has newer, answered as `no-store` since they hold secrets, and until when all Claude accounts are used up, null unless this host may switch them

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/lib/machine_sync/claude_accounts.py`](../../lib/machine_sync/claude_accounts.py.md)
- [`src/lib/machine_sync/claude_api_keys.py`](../../lib/machine_sync/claude_api_keys.py.md)
- [`src/lib/machine_sync/login_sync.py`](../../lib/machine_sync/login_sync.py.md)
- [`src/lib/machine_sync/machines.py`](../../lib/machine_sync/machines.py.md)
- [`src/lib/storage/postgres_pool.py`](../../lib/storage/postgres_pool.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`get_hosts`](#interface-get_hosts) | function | ×0 | ×0 | The hosts the composer offers, each asked now whether gigachad answers there. | `src/backend/routes/machines.py:45-48` |
| [`get_machine_statuses`](#interface-get_machine_statuses) | function | ×0 | ×0 | Ask every machine now, which takes seconds when one does not answer. | `src/backend/routes/machines.py:37-41` |
| [`get_machines`](#interface-get_machines) | function | ×0 | ×0 |  | `src/backend/routes/machines.py:22-24` |
| [`post_claude_api_keys`](#interface-post_claude_api_keys) | function | ×0 | ×0 | Answer another host of the owner with the Claude API keys this one has newer, and their spending. Holds secrets. | `src/backend/routes/machines.py:60-63` |
| [`post_claude_limit`](#interface-post_claude_limit) | function | ×0 | ×0 | Look at the Claude accounts now, since a call was refused on the asking host; null unless this one may switch them. | `src/backend/routes/machines.py:67-69` |
| [`post_logins`](#interface-post_logins) | function | ×0 | ×0 | Answer another host of the owner with the logins this one has newer (`lib.machine_sync.login_sync`). Holds secrets. | `src/backend/routes/machines.py:52-56` |
| [`put_machines`](#interface-put_machines) | function | ×0 | ×0 | Replace the whole list. | `src/backend/routes/machines.py:28-33` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/machines.py:13-18` |

<a id="interface-get_hosts"></a>

**`get_hosts`** · `src/backend/routes/machines.py:45-48` · function · ×0 files · ×0 uses

```python
async def get_hosts() -> list[HostChoice]
```

The hosts the composer offers, each asked now whether gigachad answers there.

<a id="interface-get_machine_statuses"></a>

**`get_machine_statuses`** · `src/backend/routes/machines.py:37-41` · function · ×0 files · ×0 uses

```python
async def get_machine_statuses() -> list[MachineStatus]
```

Ask every machine now, which takes seconds when one does not answer.

<a id="interface-get_machines"></a>

**`get_machines`** · `src/backend/routes/machines.py:22-24` · function · ×0 files · ×0 uses

```python
async def get_machines() -> list[Machine]
```

<a id="interface-post_claude_api_keys"></a>

**`post_claude_api_keys`** · `src/backend/routes/machines.py:60-63` · function · ×0 files · ×0 uses

```python
def post_claude_api_keys(held: dict[str, claude_api_keys.HeldKey], response: Response) -> claude_api_keys.Exchange
```

Answer another host of the owner with the Claude API keys this one has newer, and their spending. Holds secrets.

<a id="interface-post_claude_limit"></a>

**`post_claude_limit`** · `src/backend/routes/machines.py:67-69` · function · ×0 files · ×0 uses

```python
async def post_claude_limit() -> claude_api_keys.Finding | None
```

Look at the Claude accounts now, since a call was refused on the asking host; null unless this one may switch them.

<a id="interface-post_logins"></a>

**`post_logins`** · `src/backend/routes/machines.py:52-56` · function · ×0 files · ×0 uses

```python
def post_logins(held: dict[str, login_sync.HeldLogin], response: Response) -> dict[str, login_sync.NewerLogin]
```

Answer another host of the owner with the logins this one has newer (`lib.machine_sync.login_sync`). Holds secrets.

<a id="interface-put_machines"></a>

**`put_machines`** · `src/backend/routes/machines.py:28-33` · function · ×0 files · ×0 uses

```python
async def put_machines(body: list[Machine]) -> list[Machine]
```

Replace the whole list.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/machines.py:13-18` · constant · ×0 files · ×0 uses

```python
router
```
