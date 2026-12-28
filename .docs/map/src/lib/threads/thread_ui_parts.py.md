# `src/lib/threads/thread_ui_parts.py`

Output of an agent thread that people see beside its transcript: tool output, plots, widgets and `!` runs.

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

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
| [`UiPart`](#interface-UiPart) | class | ×5 | ×12 |  | `src/lib/threads/thread_ui_parts.py:39-43` |
| [`ThreadUiParts`](#interface-ThreadUiParts) | class | ×4 | ×8 | The parts of every thread; whether the user owns the thread is for the caller to check. | `src/lib/threads/thread_ui_parts.py:59-166` |
| [`PENDING_CONTEXT_KEY`](#interface-PENDING_CONTEXT_KEY) | constant | ×1 | ×1 |  | `src/lib/threads/thread_ui_parts.py:27` |
| [`WIDGET_ERROR_TOOL`](#interface-WIDGET_ERROR_TOOL) | constant | ×1 | ×1 |  | `src/lib/threads/thread_ui_parts.py:30` |
| [`CHANNEL`](#interface-CHANNEL) | constant | ×0 | ×0 |  | `src/lib/threads/thread_ui_parts.py:26` |
| [`MAX_ERRORS_PER_WIDGET_VERSION`](#interface-MAX_ERRORS_PER_WIDGET_VERSION) | constant | ×0 | ×0 |  | `src/lib/threads/thread_ui_parts.py:32` |
| [`MAX_WIDGET_ERROR_LENGTH`](#interface-MAX_WIDGET_ERROR_LENGTH) | constant | ×0 | ×0 |  | `src/lib/threads/thread_ui_parts.py:33` |
| [`PLOT_TOOL`](#interface-PLOT_TOOL) | constant | ×0 | ×0 |  | `src/lib/threads/thread_ui_parts.py:29` |
| [`WIDGET_TOOL`](#interface-WIDGET_TOOL) | constant | ×0 | ×0 |  | `src/lib/threads/thread_ui_parts.py:28` |

<a id="interface-UiPart"></a>

**`UiPart`** · `src/lib/threads/thread_ui_parts.py:39-43` · class · ×5 files · ×12 uses

```python
class UiPart
```

<a id="interface-ThreadUiParts"></a>

**`ThreadUiParts`** · `src/lib/threads/thread_ui_parts.py:59-166` · class · ×4 files · ×8 uses

```python
class ThreadUiParts
```

The parts of every thread; whether the user owns the thread is for the caller to check.

<a id="interface-PENDING_CONTEXT_KEY"></a>

**`PENDING_CONTEXT_KEY`** · `src/lib/threads/thread_ui_parts.py:27` · constant · ×1 files · ×1 uses

```python
PENDING_CONTEXT_KEY
```

<a id="interface-WIDGET_ERROR_TOOL"></a>

**`WIDGET_ERROR_TOOL`** · `src/lib/threads/thread_ui_parts.py:30` · constant · ×1 files · ×1 uses

```python
WIDGET_ERROR_TOOL
```

<a id="interface-CHANNEL"></a>

**`CHANNEL`** · `src/lib/threads/thread_ui_parts.py:26` · constant · ×0 files · ×0 uses

```python
CHANNEL
```

<a id="interface-MAX_ERRORS_PER_WIDGET_VERSION"></a>

**`MAX_ERRORS_PER_WIDGET_VERSION`** · `src/lib/threads/thread_ui_parts.py:32` · constant · ×0 files · ×0 uses

```python
MAX_ERRORS_PER_WIDGET_VERSION
```

<a id="interface-MAX_WIDGET_ERROR_LENGTH"></a>

**`MAX_WIDGET_ERROR_LENGTH`** · `src/lib/threads/thread_ui_parts.py:33` · constant · ×0 files · ×0 uses

```python
MAX_WIDGET_ERROR_LENGTH
```

<a id="interface-PLOT_TOOL"></a>

**`PLOT_TOOL`** · `src/lib/threads/thread_ui_parts.py:29` · constant · ×0 files · ×0 uses

```python
PLOT_TOOL
```

<a id="interface-WIDGET_TOOL"></a>

**`WIDGET_TOOL`** · `src/lib/threads/thread_ui_parts.py:28` · constant · ×0 files · ×0 uses

```python
WIDGET_TOOL
```
