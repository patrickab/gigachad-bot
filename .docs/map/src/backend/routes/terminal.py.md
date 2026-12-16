# `src/backend/routes/terminal.py`

Shell terminal sessions for logins with host access (`backend.identity.HOST_CAPABILITY`).

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/websocket_origin.py`](../websocket_origin.py.md)
- [`src/lib/pty_process.py`](../../lib/pty_process.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OpenMessage`](#interface-OpenMessage) | class | ×0 | ×0 |  | `src/backend/routes/terminal.py:35-39` |
| [`login_shell`](#interface-login_shell) | function | ×0 | ×0 | `$SHELL`, else the shell of the backend's user account. | `src/backend/routes/terminal.py:42-44` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/terminal.py:32` |
| [`start_directory`](#interface-start_directory) | function | ×0 | ×0 | `requested` when it is an existing directory, else the home directory. | `src/backend/routes/terminal.py:47-53` |
| [`terminal_session`](#interface-terminal_session) | function | ×0 | ×0 |  | `src/backend/routes/terminal.py:81-102` |

<a id="interface-OpenMessage"></a>

**`OpenMessage`** · `src/backend/routes/terminal.py:35-39` · class · ×0 files · ×0 uses

```python
class OpenMessage(BaseModel)
```

<a id="interface-login_shell"></a>

**`login_shell`** · `src/backend/routes/terminal.py:42-44` · function · ×0 files · ×0 uses

```python
def login_shell() -> str
```

`$SHELL`, else the shell of the backend's user account.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/terminal.py:32` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-start_directory"></a>

**`start_directory`** · `src/backend/routes/terminal.py:47-53` · function · ×0 files · ×0 uses

```python
def start_directory(requested: str | None) -> Path
```

`requested` when it is an existing directory, else the home directory.

<a id="interface-terminal_session"></a>

**`terminal_session`** · `src/backend/routes/terminal.py:81-102` · function · ×0 files · ×0 uses

```python
async def terminal_session(websocket: WebSocket, identity: RequestIdentity = Depends(get_request_identity)) -> None
```
