# `src/backend/routes/terminal.py`

WebSocket that runs a login shell on the host for the app's terminal, or shows an agent thread's running processes.

Each connection gets its own shell in the tab's working directory, which ends with the connection. When the page names an agent thread instead, the socket attaches to the tmux session in which that thread's terminal tool runs its processes.

Consumes:
- tmux on the host, and genai-host's answer which tmux socket and session hold a thread's running processes
- The websocket gate that checks origin and host access
- The page's reports of how many terminal bytes it has processed
- The record of which user owns a thread

Provides:
- Terminal bytes as binary frames both ways, control messages (open, resize, escape, processed, leave, exit) as JSON text frames
- Flow control: output waits while more than 1 MB is sent but not processed by the page
- A close reason meant for the user when a thread's processes cannot be shown: not the login's thread, none running, or genai-host failed

Invariants:
- This is code execution on the host: the origin and host-access check must run before the socket is accepted
- The first message must be a valid `open`, otherwise the socket closes with 1003
- When either direction ends, both relays are cancelled and the shell is closed
- A page that never reports progress is not held back: an older desktop app sends no reports and would stop for good
- It only attaches to an existing tmux session and never creates one: an ended process must not turn into an empty shell
- Thread ownership is checked before genai-host is asked

State:
- One shell process and the page's progress per connection, held only by its handler

Facts:
- Escape is a control message, not a byte: a program the shell runs in the foreground receives it; at the shell's own prompt, and in the running view, where tmux itself holds the terminal, the browser is told to leave
- Closing the connection ends only the attached tmux client, not the agent's processes
- A missing, relative or non-directory working directory silently falls back to the home directory
- The preview gate's relay drops close codes and reasons, so in a preview a refusal reads as a lost connection

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/reverse_proxy.py`](../reverse_proxy.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/backend/websocket_origin.py`](../websocket_origin.py.md)
- [`src/lib/foundation/upstream.py`](../../lib/foundation/upstream.py.md)
- [`src/lib/host_programs/pty_process.py`](../../lib/host_programs/pty_process.py.md)
- [`src/lib/model_access/genai_host.py`](../../lib/model_access/genai_host.py.md)
- [`src/lib/threads/thread_owners.py`](../../lib/threads/thread_owners.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AttachRefused`](#interface-AttachRefused) | class | ×0 | ×0 | The thread's processes cannot be shown: the close code and the reason the user reads. | `src/backend/routes/terminal.py:51-57` |
| [`OpenMessage`](#interface-OpenMessage) | class | ×0 | ×0 | Opens a shell in `cwd`, or with `thread` the running processes of that agent thread. | `src/backend/routes/terminal.py:41-48` |
| [`attach_command`](#interface-attach_command) | function | ×0 | ×0 | The command that shows the running processes of a thread the login owns, `AttachRefused` when there is nothing to show. | `src/backend/routes/terminal.py:60-73` |
| [`log`](#interface-log) | constant | ×0 | ×0 |  | `src/backend/routes/terminal.py:35` |
| [`login_shell`](#interface-login_shell) | function | ×0 | ×0 |  | `src/backend/routes/terminal.py:76-77` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/terminal.py:33` |
| [`start_directory`](#interface-start_directory) | function | ×0 | ×0 | *requested* when it is an existing absolute directory, else the home directory. | `src/backend/routes/terminal.py:80-86` |
| [`terminal_session`](#interface-terminal_session) | function | ×0 | ×0 |  | `src/backend/routes/terminal.py:146-169` |

<a id="interface-AttachRefused"></a>

**`AttachRefused`** · `src/backend/routes/terminal.py:51-57` · class · ×0 files · ×0 uses

```python
class AttachRefused(Exception)
```

The thread's processes cannot be shown: the close code and the reason the user reads.

<a id="interface-OpenMessage"></a>

**`OpenMessage`** · `src/backend/routes/terminal.py:41-48` · class · ×0 files · ×0 uses

```python
class OpenMessage(BaseModel)
```

Opens a shell in `cwd`, or with `thread` the running processes of that agent thread.

<a id="interface-attach_command"></a>

**`attach_command`** · `src/backend/routes/terminal.py:60-73` · function · ×0 files · ×0 uses

```python
async def attach_command(thread_id: str, identity: RequestIdentity) -> list[str]
```

The command that shows the running processes of a thread the login owns, `AttachRefused` when there is nothing to show.

<a id="interface-log"></a>

**`log`** · `src/backend/routes/terminal.py:35` · constant · ×0 files · ×0 uses

```python
log
```

<a id="interface-login_shell"></a>

**`login_shell`** · `src/backend/routes/terminal.py:76-77` · function · ×0 files · ×0 uses

```python
def login_shell() -> str
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/terminal.py:33` · constant · ×0 files · ×0 uses

```python
router
```

<a id="interface-start_directory"></a>

**`start_directory`** · `src/backend/routes/terminal.py:80-86` · function · ×0 files · ×0 uses

```python
def start_directory(requested: str | None) -> Path
```

*requested* when it is an existing absolute directory, else the home directory.

<a id="interface-terminal_session"></a>

**`terminal_session`** · `src/backend/routes/terminal.py:146-169` · function · ×0 files · ×0 uses

```python
async def terminal_session(websocket: WebSocket, identity: RequestIdentity = Depends(get_request_identity)) -> None
```
