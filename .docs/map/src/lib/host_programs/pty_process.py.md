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
| [`PtyProcess`](#interface-PtyProcess) | class | ×2 | ×5 | One process in its own session on a PTY. | `src/lib/host_programs/pty_process.py:58-201` |
| [`terminal_environment`](#interface-terminal_environment) | function | ×1 | ×1 | The environment of a user's terminal program, true color on. | `src/lib/host_programs/pty_process.py:51-55` |
| [`claim_controlling_terminal`](#interface-claim_controlling_terminal) | function | ×0 | ×0 | Make the PTY the child's controlling terminal so resizes deliver SIGWINCH. | `src/lib/host_programs/pty_process.py:39-41` |
| [`is_hung_up`](#interface-is_hung_up) | function | ×0 | ×0 | No program holds the terminal any more; output it left may still wait. | `src/lib/host_programs/pty_process.py:44-48` |
| [`set_terminal_size`](#interface-set_terminal_size) | function | ×0 | ×0 |  | `src/lib/host_programs/pty_process.py:35-36` |

<a id="interface-PtyProcess"></a>

**`PtyProcess`** · `src/lib/host_programs/pty_process.py:58-201` · class · ×2 files · ×5 uses

```python
class PtyProcess
```

One process in its own session on a PTY.

Examples
--------
>>> shell = PtyProcess.spawn(["bash", "-l"], cwd=Path.home(), rows=40, cols=120)
>>> shell.write_input(b"ls\\r")
>>> while (output := await shell.read_output()) is not None: ...
>>> await shell.close()

<a id="interface-terminal_environment"></a>

**`terminal_environment`** · `src/lib/host_programs/pty_process.py:51-55` · function · ×1 files · ×1 uses

```python
def terminal_environment() -> dict[str, str]
```

The environment of a user's terminal program, true color on.

<a id="interface-claim_controlling_terminal"></a>

**`claim_controlling_terminal`** · `src/lib/host_programs/pty_process.py:39-41` · function · ×0 files · ×0 uses

```python
def claim_controlling_terminal() -> None
```

Make the PTY the child's controlling terminal so resizes deliver SIGWINCH.

<a id="interface-is_hung_up"></a>

**`is_hung_up`** · `src/lib/host_programs/pty_process.py:44-48` · function · ×0 files · ×0 uses

```python
def is_hung_up(terminal_fd: int) -> bool
```

No program holds the terminal any more; output it left may still wait.

<a id="interface-set_terminal_size"></a>

**`set_terminal_size`** · `src/lib/host_programs/pty_process.py:35-36` · function · ×0 files · ×0 uses

```python
def set_terminal_size(fd: int, rows: int, cols: int) -> None
```
