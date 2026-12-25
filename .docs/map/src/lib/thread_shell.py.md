# `src/lib/thread_shell.py`

Runs the shell commands a user types with `!` or `!!` in an agent thread and records their output.

Terminal Pi (the coding agent) lets a user run a command from its prompt; this gives browser threads the same, run by the backend rather than by the agent. The output is shown in the thread, and for `!` it also goes in front of the user's next message so the agent sees it.

Consumes:
- `bash` on the host, in the thread's folder, as the host user
- `bwrap` on the host, for a read-only run
- The user program environment of `lib.process_owner`: the backend's own without a fixed list of names

Provides:
- A finished run with merged stdout and stderr, cut to the last 2000 lines and 50 KB as Pi does
- The thread part that shows a run, marked as waiting for the next send when it is context
- The user's text preceded by waiting command output and widget script errors

Invariants:
- The variables `lib.process_owner` lists as backend-only, such as `PGPASSWORD`, are not passed to the command; any other secret in the backend's environment is, such as `POSTGRES_PASSWORD_DEV` from `~/.secrets`
- An exit code of None means the run reached the timeout; its process group was sent SIGKILL before the run is reported
- A run cancelled while it waits for the shell or for the rest of its output kills the process group too
- A read-only run never falls back to a writable one: without bubblewrap it does not start
- A part handed over as context holds an object; anything else raises `TypeError`

Facts:
- The command writes to a pipe made here, not to `asyncio.subprocess.PIPE`: with that one, Python 3.12's `Process.wait` returns only when the pipe closes, so a background child would hold the run up to the timeout
- The event loop keeps reading the pipe after the answer: closing it would end a background child with SIGPIPE at its next write. The pipe closes with the backend process
- A run ends when the shell exits; a background child that holds the pipe open delays the answer by the output grace of 0.5 seconds
- A child that made its own session (`setsid`) is outside the process group and survives the kill
- The timeout of 600 seconds exists because an HTTP request cannot wait forever; Pi's own `!` has none
- Output is trimmed while it is read, so a command that prints endlessly does not fill memory

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/process_owner.py`](process_owner.py.md)
- [`src/lib/thread_ui_parts.py`](thread_ui_parts.py.md)

## Imported by

- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/lib/thread_sends.py`](thread_sends.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MAX_OUTPUT_BYTES`](#interface-MAX_OUTPUT_BYTES) | constant | ×0 | ×0 |  | `src/lib/thread_shell.py:36` |
| [`MAX_OUTPUT_LINES`](#interface-MAX_OUTPUT_LINES) | constant | ×0 | ×0 |  | `src/lib/thread_shell.py:35` |
| [`OUTPUT_GRACE_SECONDS`](#interface-OUTPUT_GRACE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/thread_shell.py:38` |
| [`SHELL_TIMEOUT_SECONDS`](#interface-SHELL_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/thread_shell.py:37` |
| [`SHELL_TOOL`](#interface-SHELL_TOOL) | constant | ×0 | ×0 |  | `src/lib/thread_shell.py:34` |
| [`ShellRun`](#interface-ShellRun) | class | ×0 | ×0 | A finished command: `exit_code` is None when it was killed for its timeout. | `src/lib/thread_shell.py:44-49` |
| [`may_hold_context`](#interface-may_hold_context) | function | ×0 | ×0 | Whether *message* may hold a block of `with_context`: a cheap check before `split_context` compares the stored parts. | `src/lib/thread_shell.py:166-168` |
| [`run_shell`](#interface-run_shell) | function | ×0 | ×0 | Run *command* in *cwd*; `OSError` when the folder is gone or bash, or bubblewrap for a read-only run, cannot start. | `src/lib/thread_shell.py:94-110` |
| [`shell_part`](#interface-shell_part) | function | ×0 | ×0 | The UI-only part recording *run*; a context run waits for the thread's next send. | `src/lib/thread_shell.py:147-157` |
| [`split_context`](#interface-split_context) | function | ×0 | ×0 | The parts `with_context` put before the text of *message*, and the text; compared whole, for an output can hold any… | `src/lib/thread_shell.py:171-179` |
| [`with_context`](#interface-with_context) | function | ×0 | ×0 | *text* after the pending parts: `!` runs as Pi gives them to the model, and script errors of widgets. | `src/lib/thread_shell.py:160-163` |

<a id="interface-MAX_OUTPUT_BYTES"></a>

**`MAX_OUTPUT_BYTES`** · `src/lib/thread_shell.py:36` · constant · ×0 files · ×0 uses

```python
MAX_OUTPUT_BYTES
```

<a id="interface-MAX_OUTPUT_LINES"></a>

**`MAX_OUTPUT_LINES`** · `src/lib/thread_shell.py:35` · constant · ×0 files · ×0 uses

```python
MAX_OUTPUT_LINES
```

<a id="interface-OUTPUT_GRACE_SECONDS"></a>

**`OUTPUT_GRACE_SECONDS`** · `src/lib/thread_shell.py:38` · constant · ×0 files · ×0 uses

```python
OUTPUT_GRACE_SECONDS
```

<a id="interface-SHELL_TIMEOUT_SECONDS"></a>

**`SHELL_TIMEOUT_SECONDS`** · `src/lib/thread_shell.py:37` · constant · ×0 files · ×0 uses

```python
SHELL_TIMEOUT_SECONDS
```

<a id="interface-SHELL_TOOL"></a>

**`SHELL_TOOL`** · `src/lib/thread_shell.py:34` · constant · ×0 files · ×0 uses

```python
SHELL_TOOL
```

<a id="interface-ShellRun"></a>

**`ShellRun`** · `src/lib/thread_shell.py:44-49` · class · ×0 files · ×0 uses

```python
class ShellRun
```

A finished command: `exit_code` is None when it was killed for its timeout.

<a id="interface-may_hold_context"></a>

**`may_hold_context`** · `src/lib/thread_shell.py:166-168` · function · ×0 files · ×0 uses

```python
def may_hold_context(message: str) -> bool
```

Whether *message* may hold a block of `with_context`: a cheap check before `split_context` compares the stored parts.

<a id="interface-run_shell"></a>

**`run_shell`** · `src/lib/thread_shell.py:94-110` · function · ×0 files · ×0 uses

```python
async def run_shell(command: str, cwd: Path, *, is_read_only: bool = False) -> ShellRun
```

Run *command* in *cwd*; `OSError` when the folder is gone or bash, or bubblewrap for a read-only run, cannot start.

<a id="interface-shell_part"></a>

**`shell_part`** · `src/lib/thread_shell.py:147-157` · function · ×0 files · ×0 uses

```python
def shell_part(command: str, run: ShellRun, is_context: bool) -> UiPart
```

The UI-only part recording *run*; a context run waits for the thread's next send.

<a id="interface-split_context"></a>

**`split_context`** · `src/lib/thread_shell.py:171-179` · function · ×0 files · ×0 uses

```python
def split_context(told_parts: list[UiPart], message: str) -> tuple[list[UiPart], str]
```

The parts `with_context` put before the text of *message*, and the text; compared whole, for an output can hold any text.

<a id="interface-with_context"></a>

**`with_context`** · `src/lib/thread_shell.py:160-163` · function · ×0 files · ×0 uses

```python
def with_context(parts: list[UiPart], text: str) -> str
```

*text* after the pending parts: `!` runs as Pi gives them to the model, and script errors of widgets.
