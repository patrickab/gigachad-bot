# `src/lib/thread_ui_parts.py`

UI-only parts of agent threads: long tool output for people (contract gigachad-tool-server), never model context.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/thread_owners.py`](thread_owners.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../backend/routes/tool_server.py.md)
- [`src/lib/thread_sends.py`](thread_sends.py.md)
- [`src/lib/thread_shell.py`](thread_shell.py.md)
- [`src/lib/thread_workspaces.py`](thread_workspaces.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UiPart`](#interface-UiPart) | class | ×4 | ×7 | One tool call's output for people; `tool_call_id` is the harness's id of the call, where it sent one. | `src/lib/thread_ui_parts.py:43-50` |
| [`ThreadUiParts`](#interface-ThreadUiParts) | class | ×3 | ×5 | The UI-only parts of every thread; callers check thread ownership themselves (`lib.thread_owners`). | `src/lib/thread_ui_parts.py:53-143` |
| [`PENDING_CONTEXT_KEY`](#interface-PENDING_CONTEXT_KEY) | constant | ×1 | ×1 |  | `src/lib/thread_ui_parts.py:34` |
| [`WIDGET_ERROR_TOOL`](#interface-WIDGET_ERROR_TOOL) | constant | ×1 | ×1 |  | `src/lib/thread_ui_parts.py:36` |
| [`CHANNEL`](#interface-CHANNEL) | constant | ×0 | ×0 |  | `src/lib/thread_ui_parts.py:33` |
| [`MAX_ERRORS_PER_WIDGET_VERSION`](#interface-MAX_ERRORS_PER_WIDGET_VERSION) | constant | ×0 | ×0 |  | `src/lib/thread_ui_parts.py:38` |
| [`MAX_WIDGET_ERROR_LENGTH`](#interface-MAX_WIDGET_ERROR_LENGTH) | constant | ×0 | ×0 |  | `src/lib/thread_ui_parts.py:39` |
| [`WIDGET_TOOL`](#interface-WIDGET_TOOL) | constant | ×0 | ×0 |  | `src/lib/thread_ui_parts.py:35` |

<a id="interface-UiPart"></a>

**`UiPart`** · `src/lib/thread_ui_parts.py:43-50` · class · ×4 files · ×7 uses

```python
class UiPart
```

One tool call's output for people; `tool_call_id` is the harness's id of the call, where it sent one.

<a id="interface-ThreadUiParts"></a>

**`ThreadUiParts`** · `src/lib/thread_ui_parts.py:53-143` · class · ×3 files · ×5 uses

```python
class ThreadUiParts
```

The UI-only parts of every thread; callers check thread ownership themselves (`lib.thread_owners`).

<a id="interface-PENDING_CONTEXT_KEY"></a>

**`PENDING_CONTEXT_KEY`** · `src/lib/thread_ui_parts.py:34` · constant · ×1 files · ×1 uses

```python
PENDING_CONTEXT_KEY
```

<a id="interface-WIDGET_ERROR_TOOL"></a>

**`WIDGET_ERROR_TOOL`** · `src/lib/thread_ui_parts.py:36` · constant · ×1 files · ×1 uses

```python
WIDGET_ERROR_TOOL
```

<a id="interface-CHANNEL"></a>

**`CHANNEL`** · `src/lib/thread_ui_parts.py:33` · constant · ×0 files · ×0 uses

```python
CHANNEL
```

<a id="interface-MAX_ERRORS_PER_WIDGET_VERSION"></a>

**`MAX_ERRORS_PER_WIDGET_VERSION`** · `src/lib/thread_ui_parts.py:38` · constant · ×0 files · ×0 uses

```python
MAX_ERRORS_PER_WIDGET_VERSION
```

<a id="interface-MAX_WIDGET_ERROR_LENGTH"></a>

**`MAX_WIDGET_ERROR_LENGTH`** · `src/lib/thread_ui_parts.py:39` · constant · ×0 files · ×0 uses

```python
MAX_WIDGET_ERROR_LENGTH
```

<a id="interface-WIDGET_TOOL"></a>

**`WIDGET_TOOL`** · `src/lib/thread_ui_parts.py:35` · constant · ×0 files · ×0 uses

```python
WIDGET_TOOL
```
