# `src/lib/threads/thread_shell.py`

Runs the shell commands a user types in an agent thread and passes their output on to the agent.

A `!` command's output goes to the agent with the next message; a `!!` command's output does not. Both get only the environment variables that the agent's own shell commands get, so their output does not carry the backend's secrets to the agent.

Consumes:
- `bash -lc` with the allow-listed environment of `process_owner.py`
- `bwrap` for read-only runs

Provides:
- `run_shell`: output and exit code, killed with its process group after 600 s
- `with_context` and `split_context`: put pending output and widget errors before a message and take them off again

Invariants:
- `split_context` matches whole blocks as `with_context` writes them, and `may_hold_context` relies on their opening words

Facts:
- A command that needs a key does not find it in its environment, also when the backend has it
- Output is cut to the last 2000 lines or 50 KiB
- The pipe is made with `os.pipe`: with `asyncio` pipes, waiting would wait for the pipe's end instead of the shell's
- The pipe is read to its end also after the run, since closing it would kill background processes
- A read-only run raises `FileNotFoundError` without `bwrap`

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/lib/foundation/process_owner.py`](../foundation/process_owner.py.md)
- [`src/lib/threads/thread_ui_parts.py`](thread_ui_parts.py.md)

## Imported by

- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/lib/threads/thread_sends.py`](thread_sends.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MAX_OUTPUT_BYTES`](#interface-MAX_OUTPUT_BYTES) | constant | ×0 | ×0 |  | `src/lib/threads/thread_shell.py:27` |
| [`MAX_OUTPUT_LINES`](#interface-MAX_OUTPUT_LINES) | constant | ×0 | ×0 |  | `src/lib/threads/thread_shell.py:26` |
| [`OUTPUT_GRACE_SECONDS`](#interface-OUTPUT_GRACE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/thread_shell.py:29` |
| [`SHELL_TIMEOUT_SECONDS`](#interface-SHELL_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/thread_shell.py:28` |
| [`SHELL_TOOL`](#interface-SHELL_TOOL) | constant | ×0 | ×0 |  | `src/lib/threads/thread_shell.py:24` |
| [`ShellRun`](#interface-ShellRun) | class | ×0 | ×0 | A finished command: `exit_code` is None when it was killed for its timeout. | `src/lib/threads/thread_shell.py:35-40` |
| [`may_hold_context`](#interface-may_hold_context) | function | ×0 | ×0 | False when `split_context` would find no part in *message*, whichever parts were told. | `src/lib/threads/thread_shell.py:160-162` |
| [`run_shell`](#interface-run_shell) | function | ×0 | ×0 | Run *command* in *cwd* until its shell exits, killed after `SHELL_TIMEOUT_SECONDS`; `OSError` when it cannot start. | `src/lib/threads/thread_shell.py:88-107` |
| [`shell_part`](#interface-shell_part) | function | ×0 | ×0 | The part that records *run*; with *is_context* it goes to the agent with the next message. | `src/lib/threads/thread_shell.py:141-151` |
| [`split_context`](#interface-split_context) | function | ×0 | ×0 | The parts `with_context` put before the text of *message*, and the text. | `src/lib/threads/thread_shell.py:165-174` |
| [`with_context`](#interface-with_context) | function | ×0 | ×0 | The message to the agent: *parts*, then *text*. | `src/lib/threads/thread_shell.py:154-157` |

<a id="interface-MAX_OUTPUT_BYTES"></a>

**`MAX_OUTPUT_BYTES`** · `src/lib/threads/thread_shell.py:27` · constant · ×0 files · ×0 uses

```python
MAX_OUTPUT_BYTES
```

<a id="interface-MAX_OUTPUT_LINES"></a>

**`MAX_OUTPUT_LINES`** · `src/lib/threads/thread_shell.py:26` · constant · ×0 files · ×0 uses

```python
MAX_OUTPUT_LINES
```

<a id="interface-OUTPUT_GRACE_SECONDS"></a>

**`OUTPUT_GRACE_SECONDS`** · `src/lib/threads/thread_shell.py:29` · constant · ×0 files · ×0 uses

```python
OUTPUT_GRACE_SECONDS
```

<a id="interface-SHELL_TIMEOUT_SECONDS"></a>

**`SHELL_TIMEOUT_SECONDS`** · `src/lib/threads/thread_shell.py:28` · constant · ×0 files · ×0 uses

```python
SHELL_TIMEOUT_SECONDS
```

<a id="interface-SHELL_TOOL"></a>

**`SHELL_TOOL`** · `src/lib/threads/thread_shell.py:24` · constant · ×0 files · ×0 uses

```python
SHELL_TOOL
```

<a id="interface-ShellRun"></a>

**`ShellRun`** · `src/lib/threads/thread_shell.py:35-40` · class · ×0 files · ×0 uses

```python
class ShellRun
```

A finished command: `exit_code` is None when it was killed for its timeout.

<a id="interface-may_hold_context"></a>

**`may_hold_context`** · `src/lib/threads/thread_shell.py:160-162` · function · ×0 files · ×0 uses

```python
def may_hold_context(message: str) -> bool
```

False when `split_context` would find no part in *message*, whichever parts were told.

<a id="interface-run_shell"></a>

**`run_shell`** · `src/lib/threads/thread_shell.py:88-107` · function · ×0 files · ×0 uses

```python
async def run_shell(command: str, cwd: Path, *, is_read_only: bool = False) -> ShellRun
```

Run *command* in *cwd* until its shell exits, killed after `SHELL_TIMEOUT_SECONDS`; `OSError` when it cannot start.

What the command started in the background goes on.

<a id="interface-shell_part"></a>

**`shell_part`** · `src/lib/threads/thread_shell.py:141-151` · function · ×0 files · ×0 uses

```python
def shell_part(command: str, run: ShellRun, is_context: bool) -> UiPart
```

The part that records *run*; with *is_context* it goes to the agent with the next message.

<a id="interface-split_context"></a>

**`split_context`** · `src/lib/threads/thread_shell.py:165-174` · function · ×0 files · ×0 uses

```python
def split_context(told_parts: list[UiPart], message: str) -> tuple[list[UiPart], str]
```

The parts `with_context` put before the text of *message*, and the text.

<a id="interface-with_context"></a>

**`with_context`** · `src/lib/threads/thread_shell.py:154-157` · function · ×0 files · ×0 uses

```python
def with_context(parts: list[UiPart], text: str) -> str
```

The message to the agent: *parts*, then *text*.
