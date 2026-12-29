# `src/lib/host_programs/pty_process.py`

Runs a child process on a pseudo-terminal for the app's terminals and embedded Neovim.

Consumes:
- The user's program environment, extended to a true-color terminal
- A running asyncio event loop that watches the terminal and process descriptors

Provides:
- Non-blocking input, batched output, resize, exit code and hangup of a process in its own session
- Backpressure: a program whose output is not read gets blocked

State:
- Buffered input and output per process; reading pauses once 256 KiB of output waits

Facts:
- Close shuts the terminal first, since a TUI on a live terminal waits for replies nobody sends
- Close sends SIGHUP because an interactive shell ignores SIGTERM, then SIGKILL after 2 s
- Close signals the process group only while the started process itself still runs
- A writer on a hung-up terminal is dropped, else the event loop would spin
- `NVIM` is removed from the environment, set when the backend itself runs inside a Neovim terminal

## Directory

- [`src/lib/host_programs/`](../host_programs.md)

## Imports

- [`src/lib/foundation/process_owner.py`](../foundation/process_owner.py.md)

## Imported by

- [`src/backend/routes/terminal.py`](../../backend/routes/terminal.py.md)
- [`src/lib/host_programs/neovim_session.py`](neovim_session.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PtyProcess`](#interface-PtyProcess) | class | ×2 | ×5 | One process in its own session on a PTY; a program whose output is not read gets blocked. | `src/lib/host_programs/pty_process.py:50-197` |
| [`terminal_environment`](#interface-terminal_environment) | function | ×1 | ×1 | The user's program environment for a true-color terminal. | `src/lib/host_programs/pty_process.py:43-47` |
| [`claim_controlling_terminal`](#interface-claim_controlling_terminal) | function | ×0 | ×0 | Make the PTY the child's controlling terminal so resizes deliver SIGWINCH. | `src/lib/host_programs/pty_process.py:31-33` |
| [`is_hung_up`](#interface-is_hung_up) | function | ×0 | ×0 | Whether no program holds the terminal any more; its output may still wait. | `src/lib/host_programs/pty_process.py:36-40` |
| [`set_terminal_size`](#interface-set_terminal_size) | function | ×0 | ×0 |  | `src/lib/host_programs/pty_process.py:27-28` |

<a id="interface-PtyProcess"></a>

**`PtyProcess`** · `src/lib/host_programs/pty_process.py:50-197` · class · ×2 files · ×5 uses

```python
class PtyProcess
```

One process in its own session on a PTY; a program whose output is not read gets blocked.

<a id="interface-terminal_environment"></a>

**`terminal_environment`** · `src/lib/host_programs/pty_process.py:43-47` · function · ×1 files · ×1 uses

```python
def terminal_environment() -> dict[str, str]
```

The user's program environment for a true-color terminal.

<a id="interface-claim_controlling_terminal"></a>

**`claim_controlling_terminal`** · `src/lib/host_programs/pty_process.py:31-33` · function · ×0 files · ×0 uses

```python
def claim_controlling_terminal() -> None
```

Make the PTY the child's controlling terminal so resizes deliver SIGWINCH.

<a id="interface-is_hung_up"></a>

**`is_hung_up`** · `src/lib/host_programs/pty_process.py:36-40` · function · ×0 files · ×0 uses

```python
def is_hung_up(terminal_fd: int) -> bool
```

Whether no program holds the terminal any more; its output may still wait.

<a id="interface-set_terminal_size"></a>

**`set_terminal_size`** · `src/lib/host_programs/pty_process.py:27-28` · function · ×0 files · ×0 uses

```python
def set_terminal_size(fd: int, rows: int, cols: int) -> None
```
