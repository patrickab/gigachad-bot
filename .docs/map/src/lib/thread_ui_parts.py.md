# `src/lib/thread_ui_parts.py`

UI-only parts of agent threads: long tool output for people (contract gigachad-tool-server), never model context.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/thread_owners.py`](thread_owners.py.md)

## Imported by

- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../backend/routes/tool_server.py.md)
- [`src/lib/thread_shell.py`](thread_shell.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UiPart`](#interface-UiPart) | class | ×3 | ×6 | One tool call's output for people; `tool_call_id` is the harness's id of the call, where it sent one. | `src/lib/thread_ui_parts.py:35-42` |
| [`PENDING_CONTEXT_KEY`](#interface-PENDING_CONTEXT_KEY) | constant | ×1 | ×1 |  | `src/lib/thread_ui_parts.py:31` |
| [`ThreadUiParts`](#interface-ThreadUiParts) | class | ×1 | ×3 | The UI-only parts of every thread; callers check thread ownership themselves (`lib.thread_owners`). | `src/lib/thread_ui_parts.py:45-102` |
| [`CHANNEL`](#interface-CHANNEL) | constant | ×0 | ×0 |  | `src/lib/thread_ui_parts.py:30` |

<a id="interface-UiPart"></a>

**`UiPart`** · `src/lib/thread_ui_parts.py:35-42` · class · ×3 files · ×6 uses

```python
class UiPart
```

One tool call's output for people; `tool_call_id` is the harness's id of the call, where it sent one.

<a id="interface-PENDING_CONTEXT_KEY"></a>

**`PENDING_CONTEXT_KEY`** · `src/lib/thread_ui_parts.py:31` · constant · ×1 files · ×1 uses

```python
PENDING_CONTEXT_KEY
```

<a id="interface-ThreadUiParts"></a>

**`ThreadUiParts`** · `src/lib/thread_ui_parts.py:45-102` · class · ×1 files · ×3 uses

```python
class ThreadUiParts
```

The UI-only parts of every thread; callers check thread ownership themselves (`lib.thread_owners`).

<a id="interface-CHANNEL"></a>

**`CHANNEL`** · `src/lib/thread_ui_parts.py:30` · constant · ×0 files · ×0 uses

```python
CHANNEL
```
