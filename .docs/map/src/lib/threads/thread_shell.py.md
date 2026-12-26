# `src/lib/threads/thread_shell.py`

The Pi tab's `!` and `!!` on agent threads: a shell command run by gigachad, not by the harness (contract…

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
| [`MAX_OUTPUT_BYTES`](#interface-MAX_OUTPUT_BYTES) | constant | ×0 | ×0 |  | `src/lib/threads/thread_shell.py:36` |
| [`MAX_OUTPUT_LINES`](#interface-MAX_OUTPUT_LINES) | constant | ×0 | ×0 |  | `src/lib/threads/thread_shell.py:35` |
| [`OUTPUT_GRACE_SECONDS`](#interface-OUTPUT_GRACE_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/thread_shell.py:38` |
| [`SHELL_TIMEOUT_SECONDS`](#interface-SHELL_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/threads/thread_shell.py:37` |
| [`SHELL_TOOL`](#interface-SHELL_TOOL) | constant | ×0 | ×0 |  | `src/lib/threads/thread_shell.py:34` |
| [`ShellRun`](#interface-ShellRun) | class | ×0 | ×0 | A finished command: `exit_code` is None when it was killed for its timeout. | `src/lib/threads/thread_shell.py:44-49` |
| [`may_hold_context`](#interface-may_hold_context) | function | ×0 | ×0 | Whether *message* may hold a block of `with_context`: a cheap check before `split_context` compares the stored parts. | `src/lib/threads/thread_shell.py:166-168` |
| [`run_shell`](#interface-run_shell) | function | ×0 | ×0 | Run *command* in *cwd*; `OSError` when the folder is gone or bash, or bubblewrap for a read-only run, cannot start. | `src/lib/threads/thread_shell.py:94-110` |
| [`shell_part`](#interface-shell_part) | function | ×0 | ×0 | The UI-only part recording *run*; a context run waits for the thread's next send. | `src/lib/threads/thread_shell.py:147-157` |
| [`split_context`](#interface-split_context) | function | ×0 | ×0 | The parts `with_context` put before the text of *message*, and the text; compared whole, for an output can hold any… | `src/lib/threads/thread_shell.py:171-179` |
| [`with_context`](#interface-with_context) | function | ×0 | ×0 | *text* after the pending parts: `!` runs as Pi gives them to the model, and script errors of widgets. | `src/lib/threads/thread_shell.py:160-163` |

<a id="interface-MAX_OUTPUT_BYTES"></a>

**`MAX_OUTPUT_BYTES`** · `src/lib/threads/thread_shell.py:36` · constant · ×0 files · ×0 uses

```python
MAX_OUTPUT_BYTES
```

<a id="interface-MAX_OUTPUT_LINES"></a>

**`MAX_OUTPUT_LINES`** · `src/lib/threads/thread_shell.py:35` · constant · ×0 files · ×0 uses

```python
MAX_OUTPUT_LINES
```

<a id="interface-OUTPUT_GRACE_SECONDS"></a>

**`OUTPUT_GRACE_SECONDS`** · `src/lib/threads/thread_shell.py:38` · constant · ×0 files · ×0 uses

```python
OUTPUT_GRACE_SECONDS
```

<a id="interface-SHELL_TIMEOUT_SECONDS"></a>

**`SHELL_TIMEOUT_SECONDS`** · `src/lib/threads/thread_shell.py:37` · constant · ×0 files · ×0 uses

```python
SHELL_TIMEOUT_SECONDS
```

<a id="interface-SHELL_TOOL"></a>

**`SHELL_TOOL`** · `src/lib/threads/thread_shell.py:34` · constant · ×0 files · ×0 uses

```python
SHELL_TOOL
```

<a id="interface-ShellRun"></a>

**`ShellRun`** · `src/lib/threads/thread_shell.py:44-49` · class · ×0 files · ×0 uses

```python
class ShellRun
```

A finished command: `exit_code` is None when it was killed for its timeout.

<a id="interface-may_hold_context"></a>

**`may_hold_context`** · `src/lib/threads/thread_shell.py:166-168` · function · ×0 files · ×0 uses

```python
def may_hold_context(message: str) -> bool
```

Whether *message* may hold a block of `with_context`: a cheap check before `split_context` compares the stored parts.

<a id="interface-run_shell"></a>

**`run_shell`** · `src/lib/threads/thread_shell.py:94-110` · function · ×0 files · ×0 uses

```python
async def run_shell(command: str, cwd: Path, *, is_read_only: bool = False) -> ShellRun
```

Run *command* in *cwd*; `OSError` when the folder is gone or bash, or bubblewrap for a read-only run, cannot start.

<a id="interface-shell_part"></a>

**`shell_part`** · `src/lib/threads/thread_shell.py:147-157` · function · ×0 files · ×0 uses

```python
def shell_part(command: str, run: ShellRun, is_context: bool) -> UiPart
```

The UI-only part recording *run*; a context run waits for the thread's next send.

<a id="interface-split_context"></a>

**`split_context`** · `src/lib/threads/thread_shell.py:171-179` · function · ×0 files · ×0 uses

```python
def split_context(told_parts: list[UiPart], message: str) -> tuple[list[UiPart], str]
```

The parts `with_context` put before the text of *message*, and the text; compared whole, for an output can hold any text.

<a id="interface-with_context"></a>

**`with_context`** · `src/lib/threads/thread_shell.py:160-163` · function · ×0 files · ×0 uses

```python
def with_context(parts: list[UiPart], text: str) -> str
```

*text* after the pending parts: `!` runs as Pi gives them to the model, and script errors of widgets.
