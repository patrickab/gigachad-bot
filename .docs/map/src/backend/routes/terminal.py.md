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
| [`OpenMessage`](#interface-OpenMessage) | class | ×0 | ×0 |  | `src/backend/routes/terminal.py:41-46` |
| [`agent_session_command`](#interface-agent_session_command) | function | ×0 | ×0 | tmux attaching a throwaway session grouped with `directory`'s agent-proc session (its windows are the running… | `src/backend/routes/terminal.py:49-53` |
| [`login_shell`](#interface-login_shell) | function | ×0 | ×0 | `$SHELL`, else the shell of the backend's user account. | `src/backend/routes/terminal.py:56-58` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/terminal.py:38` |
| [`start_directory`](#interface-start_directory) | function | ×0 | ×0 | `requested` when it is an existing directory, else the home directory. | `src/backend/routes/terminal.py:61-67` |
| [`terminal_session`](#interface-terminal_session) | function | ×0 | ×0 |  | `src/backend/routes/terminal.py:95-123` |

<a id="interface-OpenMessage"></a>

**`OpenMessage`** · `src/backend/routes/terminal.py:41-46` · class · ×0 files · ×0 uses

```python
class OpenMessage(BaseModel)
```

<a id="interface-agent_session_command"></a>

**`agent_session_command`** · `src/backend/routes/terminal.py:49-53` · function · ×0 files · ×0 uses

```python
def agent_session_command(directory: Path) -> list[str]
```

tmux attaching a throwaway session grouped with `directory`'s agent-proc session (its windows are the running processes).

<a id="interface-login_shell"></a>

**`login_shell`** · `src/backend/routes/terminal.py:56-58` · function · ×0 files · ×0 uses

```python
def login_shell() -> str
```

`$SHELL`, else the shell of the backend's user account.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/terminal.py:38` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-start_directory"></a>

**`start_directory`** · `src/backend/routes/terminal.py:61-67` · function · ×0 files · ×0 uses

```python
def start_directory(requested: str | None) -> Path
```

`requested` when it is an existing directory, else the home directory.

<a id="interface-terminal_session"></a>

**`terminal_session`** · `src/backend/routes/terminal.py:95-123` · function · ×0 files · ×0 uses

```python
async def terminal_session(websocket: WebSocket, identity: RequestIdentity = Depends(get_request_identity)) -> None
```
