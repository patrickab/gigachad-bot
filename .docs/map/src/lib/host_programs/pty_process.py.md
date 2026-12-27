# `src/lib/host_programs/pty_process.py`

A child process on a pseudo-terminal: bytes in and out, resizes, and a hangup on close.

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
| [`PtyProcess`](#interface-PtyProcess) | class | ×2 | ×5 | One process in its own session on a PTY; a program whose output is not read gets blocked. | `src/lib/host_programs/pty_process.py:50-185` |
| [`terminal_environment`](#interface-terminal_environment) | function | ×1 | ×1 | The user's program environment for a true-color terminal. | `src/lib/host_programs/pty_process.py:43-47` |
| [`claim_controlling_terminal`](#interface-claim_controlling_terminal) | function | ×0 | ×0 | Make the PTY the child's controlling terminal so resizes deliver SIGWINCH. | `src/lib/host_programs/pty_process.py:31-33` |
| [`is_hung_up`](#interface-is_hung_up) | function | ×0 | ×0 | Whether no program holds the terminal any more; its output may still wait. | `src/lib/host_programs/pty_process.py:36-40` |
| [`set_terminal_size`](#interface-set_terminal_size) | function | ×0 | ×0 |  | `src/lib/host_programs/pty_process.py:27-28` |

<a id="interface-PtyProcess"></a>

**`PtyProcess`** · `src/lib/host_programs/pty_process.py:50-185` · class · ×2 files · ×5 uses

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
