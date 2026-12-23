# `src/lib/thread_shell.py`

The Pi tab's `!` and `!!` on agent threads: a shell command run by gigachad, not by the harness (contract…

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/factory_cli.py`](factory_cli.py.md)
- [`src/lib/thread_ui_parts.py`](thread_ui_parts.py.md)

## Imported by

- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/lib/thread_sends.py`](thread_sends.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MAX_OUTPUT_BYTES`](#interface-MAX_OUTPUT_BYTES) | constant | ×0 | ×0 |  | `src/lib/thread_shell.py:30` |
| [`MAX_OUTPUT_LINES`](#interface-MAX_OUTPUT_LINES) | constant | ×0 | ×0 |  | `src/lib/thread_shell.py:29` |
| [`READ_CHUNK_BYTES`](#interface-READ_CHUNK_BYTES) | constant | ×0 | ×0 |  | `src/lib/thread_shell.py:32` |
| [`SHELL_TIMEOUT_SECONDS`](#interface-SHELL_TIMEOUT_SECONDS) | constant | ×0 | ×0 |  | `src/lib/thread_shell.py:31` |
| [`SHELL_TOOL`](#interface-SHELL_TOOL) | constant | ×0 | ×0 |  | `src/lib/thread_shell.py:28` |
| [`ShellRun`](#interface-ShellRun) | class | ×0 | ×0 | A finished command: `exit_code` is None when it was killed for its timeout. | `src/lib/thread_shell.py:36-41` |
| [`run_shell`](#interface-run_shell) | function | ×0 | ×0 | Run *command* in *cwd*; `OSError` when the folder is gone or bash cannot start. | `src/lib/thread_shell.py:67-92` |
| [`shell_part`](#interface-shell_part) | function | ×0 | ×0 | The UI-only part recording *run*; a context run waits for the thread's next send. | `src/lib/thread_shell.py:102-112` |
| [`with_context`](#interface-with_context) | function | ×0 | ×0 | *text* after the pending parts: `!` runs as Pi gives them to the model, and script errors of widgets. | `src/lib/thread_shell.py:115-118` |

<a id="interface-MAX_OUTPUT_BYTES"></a>

**`MAX_OUTPUT_BYTES`** · `src/lib/thread_shell.py:30` · constant · ×0 files · ×0 uses

```python
MAX_OUTPUT_BYTES
```

<a id="interface-MAX_OUTPUT_LINES"></a>

**`MAX_OUTPUT_LINES`** · `src/lib/thread_shell.py:29` · constant · ×0 files · ×0 uses

```python
MAX_OUTPUT_LINES
```

<a id="interface-READ_CHUNK_BYTES"></a>

**`READ_CHUNK_BYTES`** · `src/lib/thread_shell.py:32` · constant · ×0 files · ×0 uses

```python
READ_CHUNK_BYTES
```

<a id="interface-SHELL_TIMEOUT_SECONDS"></a>

**`SHELL_TIMEOUT_SECONDS`** · `src/lib/thread_shell.py:31` · constant · ×0 files · ×0 uses

```python
SHELL_TIMEOUT_SECONDS
```

<a id="interface-SHELL_TOOL"></a>

**`SHELL_TOOL`** · `src/lib/thread_shell.py:28` · constant · ×0 files · ×0 uses

```python
SHELL_TOOL
```

<a id="interface-ShellRun"></a>

**`ShellRun`** · `src/lib/thread_shell.py:36-41` · class · ×0 files · ×0 uses

```python
class ShellRun
```

A finished command: `exit_code` is None when it was killed for its timeout.

<a id="interface-run_shell"></a>

**`run_shell`** · `src/lib/thread_shell.py:67-92` · function · ×0 files · ×0 uses

```python
async def run_shell(command: str, cwd: Path) -> ShellRun
```

Run *command* in *cwd*; `OSError` when the folder is gone or bash cannot start.

<a id="interface-shell_part"></a>

**`shell_part`** · `src/lib/thread_shell.py:102-112` · function · ×0 files · ×0 uses

```python
def shell_part(command: str, run: ShellRun, is_context: bool) -> UiPart
```

The UI-only part recording *run*; a context run waits for the thread's next send.

<a id="interface-with_context"></a>

**`with_context`** · `src/lib/thread_shell.py:115-118` · function · ×0 files · ×0 uses

```python
def with_context(parts: list[UiPart], text: str) -> str
```

*text* after the pending parts: `!` runs as Pi gives them to the model, and script errors of widgets.
