# `src/lib/pty_process.py`

A child process on a pseudo-terminal: bytes in and out, resizes, and a hangup on close.

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/backend/routes/terminal.py`](../backend/routes/terminal.py.md)
- [`src/lib/neovim_session.py`](neovim_session.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PtyProcess`](#interface-PtyProcess) | class | ×2 | ×5 | One process in its own session on a PTY. | `src/lib/pty_process.py:39-140` |
| [`terminal_environment`](#interface-terminal_environment) | function | ×1 | ×1 | The backend's environment for a terminal program, true color on. | `src/lib/pty_process.py:32-36` |
| [`claim_controlling_terminal`](#interface-claim_controlling_terminal) | function | ×0 | ×0 | Make the PTY the child's controlling terminal so resizes deliver SIGWINCH. | `src/lib/pty_process.py:27-29` |
| [`set_terminal_size`](#interface-set_terminal_size) | function | ×0 | ×0 |  | `src/lib/pty_process.py:23-24` |

<a id="interface-PtyProcess"></a>

**`PtyProcess`** · `src/lib/pty_process.py:39-140` · class · ×2 files · ×5 uses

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

**`terminal_environment`** · `src/lib/pty_process.py:32-36` · function · ×1 files · ×1 uses

```python
def terminal_environment() -> dict[str, str]
```

The backend's environment for a terminal program, true color on.

<a id="interface-claim_controlling_terminal"></a>

**`claim_controlling_terminal`** · `src/lib/pty_process.py:27-29` · function · ×0 files · ×0 uses

```python
def claim_controlling_terminal() -> None
```

Make the PTY the child's controlling terminal so resizes deliver SIGWINCH.

<a id="interface-set_terminal_size"></a>

**`set_terminal_size`** · `src/lib/pty_process.py:23-24` · function · ×0 files · ×0 uses

```python
def set_terminal_size(fd: int, rows: int, cols: int) -> None
```
