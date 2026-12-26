# `src/lib/threads/thread_ui_parts.py`

UI-only parts of agent threads: long tool output for people (contract gigachad-tool-server), never model context.

## Directory

- [`src/lib/threads/`](../threads.md)

## Imports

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
| [`UiPart`](#interface-UiPart) | class | ×5 | ×12 | One tool call's output for people. | `src/lib/threads/thread_ui_parts.py:50-56` |
| [`ThreadUiParts`](#interface-ThreadUiParts) | class | ×4 | ×8 | The UI-only parts of every thread; callers check thread ownership themselves (`lib.threads.thread_owners`). | `src/lib/threads/thread_ui_parts.py:72-182` |
| [`PENDING_CONTEXT_KEY`](#interface-PENDING_CONTEXT_KEY) | constant | ×1 | ×1 |  | `src/lib/threads/thread_ui_parts.py:38` |
| [`WIDGET_ERROR_TOOL`](#interface-WIDGET_ERROR_TOOL) | constant | ×1 | ×1 |  | `src/lib/threads/thread_ui_parts.py:41` |
| [`CHANNEL`](#interface-CHANNEL) | constant | ×0 | ×0 |  | `src/lib/threads/thread_ui_parts.py:37` |
| [`MAX_ERRORS_PER_WIDGET_VERSION`](#interface-MAX_ERRORS_PER_WIDGET_VERSION) | constant | ×0 | ×0 |  | `src/lib/threads/thread_ui_parts.py:43` |
| [`MAX_WIDGET_ERROR_LENGTH`](#interface-MAX_WIDGET_ERROR_LENGTH) | constant | ×0 | ×0 |  | `src/lib/threads/thread_ui_parts.py:44` |
| [`PLOT_TOOL`](#interface-PLOT_TOOL) | constant | ×0 | ×0 |  | `src/lib/threads/thread_ui_parts.py:40` |
| [`WIDGET_TOOL`](#interface-WIDGET_TOOL) | constant | ×0 | ×0 |  | `src/lib/threads/thread_ui_parts.py:39` |

<a id="interface-UiPart"></a>

**`UiPart`** · `src/lib/threads/thread_ui_parts.py:50-56` · class · ×5 files · ×12 uses

```python
class UiPart
```

One tool call's output for people.

<a id="interface-ThreadUiParts"></a>

**`ThreadUiParts`** · `src/lib/threads/thread_ui_parts.py:72-182` · class · ×4 files · ×8 uses

```python
class ThreadUiParts
```

The UI-only parts of every thread; callers check thread ownership themselves (`lib.threads.thread_owners`).

<a id="interface-PENDING_CONTEXT_KEY"></a>

**`PENDING_CONTEXT_KEY`** · `src/lib/threads/thread_ui_parts.py:38` · constant · ×1 files · ×1 uses

```python
PENDING_CONTEXT_KEY
```

<a id="interface-WIDGET_ERROR_TOOL"></a>

**`WIDGET_ERROR_TOOL`** · `src/lib/threads/thread_ui_parts.py:41` · constant · ×1 files · ×1 uses

```python
WIDGET_ERROR_TOOL
```

<a id="interface-CHANNEL"></a>

**`CHANNEL`** · `src/lib/threads/thread_ui_parts.py:37` · constant · ×0 files · ×0 uses

```python
CHANNEL
```

<a id="interface-MAX_ERRORS_PER_WIDGET_VERSION"></a>

**`MAX_ERRORS_PER_WIDGET_VERSION`** · `src/lib/threads/thread_ui_parts.py:43` · constant · ×0 files · ×0 uses

```python
MAX_ERRORS_PER_WIDGET_VERSION
```

<a id="interface-MAX_WIDGET_ERROR_LENGTH"></a>

**`MAX_WIDGET_ERROR_LENGTH`** · `src/lib/threads/thread_ui_parts.py:44` · constant · ×0 files · ×0 uses

```python
MAX_WIDGET_ERROR_LENGTH
```

<a id="interface-PLOT_TOOL"></a>

**`PLOT_TOOL`** · `src/lib/threads/thread_ui_parts.py:40` · constant · ×0 files · ×0 uses

```python
PLOT_TOOL
```

<a id="interface-WIDGET_TOOL"></a>

**`WIDGET_TOOL`** · `src/lib/threads/thread_ui_parts.py:39` · constant · ×0 files · ×0 uses

```python
WIDGET_TOOL
```
