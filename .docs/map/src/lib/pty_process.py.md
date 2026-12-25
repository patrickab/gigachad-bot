# `src/lib/pty_process.py`

Runs a program on a pseudo-terminal, so a shell or terminal app can be driven from the backend.

Consumes:
- A running asyncio event loop, on which the terminal is read and written
- POSIX pseudo-terminals, process groups and signals

Provides:
- All output waiting so far as one chunk, input, and resizes that reach the program
- Backpressure: a program whose output nobody takes is held back by the kernel and loses nothing
- Whether the program itself holds the terminal, i.e. a shell is at its prompt
- A close that hangs up the process group and kills it after a 2 s grace period, also for a program held back

Invariants:
- The child must start in its own session with the terminal as its controlling one, or resizes send no signal and group signals miss
- The terminal descriptor stays non-blocking: a blocking write to a program that does not read stops every request of the worker

State:
- The terminal descriptor, set to -1 once closed
- Unread output, bounded at about 256 KB, and input the terminal has no room for yet, unbounded, dropped once no program holds the terminal

Facts:
- The end of output is signalled by a single None: reading again after it waits forever
- One turn collects about 4 KB from many small reads: the kernel returns a fast program's output in pieces of some 30 bytes, and one frame each floods a browser
- Close uses a hangup because an interactive shell ignores SIGTERM
- The terminal closes before the process is signalled, since a full-screen program on a live terminal waits for replies nobody sends
- Close signals the group only while the program itself still runs, so children it left behind are not killed
- The NVIM variable is removed because the backend may itself run inside a Neovim terminal
- A terminal no program holds any more stays writable but takes nothing: input kept for it would spin the event loop. A live terminal that is full refuses the same way, so a refused write drops input only on a reported hangup; closing the terminal drops it too

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/process_owner.py`](process_owner.py.md)

## Imported by

- [`src/backend/routes/terminal.py`](../backend/routes/terminal.py.md)
- [`src/lib/neovim_session.py`](neovim_session.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PtyProcess`](#interface-PtyProcess) | class | ×2 | ×5 | One process in its own session on a PTY. | `src/lib/pty_process.py:58-201` |
| [`terminal_environment`](#interface-terminal_environment) | function | ×1 | ×1 | The environment of a user's terminal program, true color on. | `src/lib/pty_process.py:51-55` |
| [`claim_controlling_terminal`](#interface-claim_controlling_terminal) | function | ×0 | ×0 | Make the PTY the child's controlling terminal so resizes deliver SIGWINCH. | `src/lib/pty_process.py:39-41` |
| [`is_hung_up`](#interface-is_hung_up) | function | ×0 | ×0 | No program holds the terminal any more; output it left may still wait. | `src/lib/pty_process.py:44-48` |
| [`set_terminal_size`](#interface-set_terminal_size) | function | ×0 | ×0 |  | `src/lib/pty_process.py:35-36` |

<a id="interface-PtyProcess"></a>

**`PtyProcess`** · `src/lib/pty_process.py:58-201` · class · ×2 files · ×5 uses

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

**`terminal_environment`** · `src/lib/pty_process.py:51-55` · function · ×1 files · ×1 uses

```python
def terminal_environment() -> dict[str, str]
```

The environment of a user's terminal program, true color on.

<a id="interface-claim_controlling_terminal"></a>

**`claim_controlling_terminal`** · `src/lib/pty_process.py:39-41` · function · ×0 files · ×0 uses

```python
def claim_controlling_terminal() -> None
```

Make the PTY the child's controlling terminal so resizes deliver SIGWINCH.

<a id="interface-is_hung_up"></a>

**`is_hung_up`** · `src/lib/pty_process.py:44-48` · function · ×0 files · ×0 uses

```python
def is_hung_up(terminal_fd: int) -> bool
```

No program holds the terminal any more; output it left may still wait.

<a id="interface-set_terminal_size"></a>

**`set_terminal_size`** · `src/lib/pty_process.py:35-36` · function · ×0 files · ×0 uses

```python
def set_terminal_size(fd: int, rows: int, cols: int) -> None
```
