# `perf/session_cleanup.py`

`python -m perf.session_cleanup [--delete]` removes old tool output from Pi's session files; without the flag it only…

## Directory

- [`perf/`](../perf.md)

## Imports

- [`perf/session_links.py`](session_links.py.md)
- [`perf/tool_calls.py`](tool_calls.py.md)
- [`src/lib/factory_client/factory_cli.py`](../src/lib/factory_client/factory_cli.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CleanedSession`](#interface-CleanedSession) | class | ×0 | ×0 | What cleaning one session did or would do. | `perf/session_cleanup.py:79-84` |
| [`ENDED_TASK_STATES`](#interface-ENDED_TASK_STATES) | constant | ×0 | ×0 |  | `perf/session_cleanup.py:52` |
| [`MAX_IDLE`](#interface-MAX_IDLE) | constant | ×0 | ×0 |  | `perf/session_cleanup.py:50` |
| [`MAX_KEPT_ARGUMENT_CHARACTERS`](#interface-MAX_KEPT_ARGUMENT_CHARACTERS) | constant | ×0 | ×0 |  | `perf/session_cleanup.py:51` |
| [`REPORTS_FOLDER`](#interface-REPORTS_FOLDER) | constant | ×0 | ×0 |  | `perf/session_cleanup.py:53` |
| [`REPORT_NAME`](#interface-REPORT_NAME) | constant | ×0 | ×0 |  | `perf/session_cleanup.py:54` |
| [`TOOL_CALLS_SECTION`](#interface-TOOL_CALLS_SECTION) | constant | ×0 | ×0 |  | `perf/session_cleanup.py:55` |
| [`ToolAnalysis`](#interface-ToolAnalysis) | class | ×0 | ×0 | What the factory's analyses tell of tool calls. | `perf/session_cleanup.py:70-75` |
| [`UUID`](#interface-UUID) | constant | ×0 | ×0 |  | `perf/session_cleanup.py:56` |
| [`ask_open_work`](#interface-ask_open_work) | function | ×0 | ×0 | Ask the factory for the ids of all it has not ended: waves, tasks with their sessions, and workspaces. | `perf/session_cleanup.py:111-118` |
| [`clean_sessions`](#interface-clean_sessions) | function | ×0 | ×0 | Clean every session a rule applies to and return those that had anything to remove. | `perf/session_cleanup.py:87-108` |
| [`main`](#interface-main) | function | ×0 | ×0 |  | `perf/session_cleanup.py:356-366` |
| [`read_tool_analysis`](#interface-read_tool_analysis) | function | ×0 | ×0 | Read what the reports of the factory's rounds say of tool calls. | `perf/session_cleanup.py:121-132` |
| [`without_tool_output`](#interface-without_tool_output) | function | ×0 | ×0 | Return the entries without the output and long arguments of tool calls; every entry keeps its place and ids. | `perf/session_cleanup.py:135-140` |

<a id="interface-CleanedSession"></a>

**`CleanedSession`** · `perf/session_cleanup.py:79-84` · class · ×0 files · ×0 uses

```python
class CleanedSession
```

What cleaning one session did or would do.

<a id="interface-ENDED_TASK_STATES"></a>

**`ENDED_TASK_STATES`** · `perf/session_cleanup.py:52` · constant · ×0 files · ×0 uses

```python
ENDED_TASK_STATES
```

<a id="interface-MAX_IDLE"></a>

**`MAX_IDLE`** · `perf/session_cleanup.py:50` · constant · ×0 files · ×0 uses

```python
MAX_IDLE
```

<a id="interface-MAX_KEPT_ARGUMENT_CHARACTERS"></a>

**`MAX_KEPT_ARGUMENT_CHARACTERS`** · `perf/session_cleanup.py:51` · constant · ×0 files · ×0 uses

```python
MAX_KEPT_ARGUMENT_CHARACTERS
```

<a id="interface-REPORTS_FOLDER"></a>

**`REPORTS_FOLDER`** · `perf/session_cleanup.py:53` · constant · ×0 files · ×0 uses

```python
REPORTS_FOLDER
```

<a id="interface-REPORT_NAME"></a>

**`REPORT_NAME`** · `perf/session_cleanup.py:54` · constant · ×0 files · ×0 uses

```python
REPORT_NAME
```

<a id="interface-TOOL_CALLS_SECTION"></a>

**`TOOL_CALLS_SECTION`** · `perf/session_cleanup.py:55` · constant · ×0 files · ×0 uses

```python
TOOL_CALLS_SECTION
```

<a id="interface-ToolAnalysis"></a>

**`ToolAnalysis`** · `perf/session_cleanup.py:70-75` · class · ×0 files · ×0 uses

```python
class ToolAnalysis
```

What the factory's analyses tell of tool calls.

<a id="interface-UUID"></a>

**`UUID`** · `perf/session_cleanup.py:56` · constant · ×0 files · ×0 uses

```python
UUID
```

<a id="interface-ask_open_work"></a>

**`ask_open_work`** · `perf/session_cleanup.py:111-118` · function · ×0 files · ×0 uses

```python
async def ask_open_work() -> frozenset[str]
```

Ask the factory for the ids of all it has not ended: waves, tasks with their sessions, and workspaces.

<a id="interface-clean_sessions"></a>

**`clean_sessions`** · `perf/session_cleanup.py:87-108` · function · ×0 files · ×0 uses

```python
def clean_sessions(
    analysis: ToolAnalysis, open_work: frozenset[str], is_deleting: bool, now: datetime, failures: list[Exception]
) -> list[CleanedSession]
```

Clean every session a rule applies to and return those that had anything to remove.

A session that cannot be processed stays as it is and adds to `failures`; the others still have their turn.

<a id="interface-main"></a>

**`main`** · `perf/session_cleanup.py:356-366` · function · ×0 files · ×0 uses

```python
def main() -> None
```

<a id="interface-read_tool_analysis"></a>

**`read_tool_analysis`** · `perf/session_cleanup.py:121-132` · function · ×0 files · ×0 uses

```python
def read_tool_analysis() -> ToolAnalysis
```

Read what the reports of the factory's rounds say of tool calls.

<a id="interface-without_tool_output"></a>

**`without_tool_output`** · `perf/session_cleanup.py:135-140` · function · ×0 files · ×0 uses

```python
def without_tool_output(entries: list[Entry], keeps_failures: bool) -> list[Entry]
```

Return the entries without the output and long arguments of tool calls; every entry keeps its place and ids.
