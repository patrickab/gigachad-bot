# `src/lib/threads/thread_ui_parts.py`

Stores what people see beside an agent thread's transcript: tool output, plots, widgets and shell runs.

Some parts, `!` shell runs and script errors of widgets (small pages the agent shows), are also marked to go to the agent with the next message.

Consumes:
- The `thread_ui_parts` table and its `NOTIFY` channel

Provides:
- `ThreadUiParts`: add and list parts, a plot's figure and a widget's newest version
- Widget errors kept for the agent, and pending parts handed out once or put back

Facts:
- Callers check ownership
- NUL characters are replaced, as PostgreSQL's `jsonb` refuses them
- `parts` leaves out plot figures, which `figure` reads singly
- A widget version keeps at most 3 distinct errors of 500 characters, so a failing loop cannot fill the agent's context
- `told_context` excludes `!!` runs, whose `context` is false

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

- [`src/lib/foundation/upstream.py`](../foundation/upstream.py.md)
- [`src/lib/storage/postgres_pool.py`](../storage/postgres_pool.py.md)
- [`src/lib/threads/thread_owners.py`](thread_owners.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/backend/routes/threads.py`](../../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../../backend/routes/tool_server.py.md)
- [`src/backend/thread_feed.py`](../../backend/thread_feed.py.md)
- [`src/lib/threads/thread_sends.py`](thread_sends.py.md)
- [`src/lib/threads/thread_shell.py`](thread_shell.py.md)
- [`src/lib/threads/thread_workspaces.py`](thread_workspaces.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UiPart`](#interface-UiPart) | class | ×5 | ×12 |  | `src/lib/threads/thread_ui_parts.py:40-46` |
| [`ThreadUiParts`](#interface-ThreadUiParts) | class | ×4 | ×8 | The parts of every thread; whether the user owns the thread is for the caller to check. | `src/lib/threads/thread_ui_parts.py:62-169` |
| [`PENDING_CONTEXT_KEY`](#interface-PENDING_CONTEXT_KEY) | constant | ×1 | ×1 |  | `src/lib/threads/thread_ui_parts.py:28` |
| [`WIDGET_ERROR_TOOL`](#interface-WIDGET_ERROR_TOOL) | constant | ×1 | ×1 |  | `src/lib/threads/thread_ui_parts.py:31` |
| [`CHANNEL`](#interface-CHANNEL) | constant | ×0 | ×0 |  | `src/lib/threads/thread_ui_parts.py:27` |
| [`MAX_ERRORS_PER_WIDGET_VERSION`](#interface-MAX_ERRORS_PER_WIDGET_VERSION) | constant | ×0 | ×0 |  | `src/lib/threads/thread_ui_parts.py:33` |
| [`MAX_WIDGET_ERROR_LENGTH`](#interface-MAX_WIDGET_ERROR_LENGTH) | constant | ×0 | ×0 |  | `src/lib/threads/thread_ui_parts.py:34` |
| [`PLOT_TOOL`](#interface-PLOT_TOOL) | constant | ×0 | ×0 |  | `src/lib/threads/thread_ui_parts.py:30` |
| [`WIDGET_TOOL`](#interface-WIDGET_TOOL) | constant | ×0 | ×0 |  | `src/lib/threads/thread_ui_parts.py:29` |

<a id="interface-UiPart"></a>

**`UiPart`** · `src/lib/threads/thread_ui_parts.py:40-46` · class · ×5 files · ×12 uses

```python
class UiPart
```

<a id="interface-ThreadUiParts"></a>

**`ThreadUiParts`** · `src/lib/threads/thread_ui_parts.py:62-169` · class · ×4 files · ×8 uses

```python
class ThreadUiParts
```

The parts of every thread; whether the user owns the thread is for the caller to check.

<a id="interface-PENDING_CONTEXT_KEY"></a>

**`PENDING_CONTEXT_KEY`** · `src/lib/threads/thread_ui_parts.py:28` · constant · ×1 files · ×1 uses

```python
PENDING_CONTEXT_KEY
```

<a id="interface-WIDGET_ERROR_TOOL"></a>

**`WIDGET_ERROR_TOOL`** · `src/lib/threads/thread_ui_parts.py:31` · constant · ×1 files · ×1 uses

```python
WIDGET_ERROR_TOOL
```

<a id="interface-CHANNEL"></a>

**`CHANNEL`** · `src/lib/threads/thread_ui_parts.py:27` · constant · ×0 files · ×0 uses

```python
CHANNEL
```

<a id="interface-MAX_ERRORS_PER_WIDGET_VERSION"></a>

**`MAX_ERRORS_PER_WIDGET_VERSION`** · `src/lib/threads/thread_ui_parts.py:33` · constant · ×0 files · ×0 uses

```python
MAX_ERRORS_PER_WIDGET_VERSION
```

<a id="interface-MAX_WIDGET_ERROR_LENGTH"></a>

**`MAX_WIDGET_ERROR_LENGTH`** · `src/lib/threads/thread_ui_parts.py:34` · constant · ×0 files · ×0 uses

```python
MAX_WIDGET_ERROR_LENGTH
```

<a id="interface-PLOT_TOOL"></a>

**`PLOT_TOOL`** · `src/lib/threads/thread_ui_parts.py:30` · constant · ×0 files · ×0 uses

```python
PLOT_TOOL
```

<a id="interface-WIDGET_TOOL"></a>

**`WIDGET_TOOL`** · `src/lib/threads/thread_ui_parts.py:29` · constant · ×0 files · ×0 uses

```python
WIDGET_TOOL
```
