# `src/lib/thread_ui_parts.py`

Stores tool output that agent threads show to people only, such as widgets, notices and command output.

Some output is meant for the user and would only fill the agent's context: long tool results, interactive widgets, workspace notices, commands the user ran. It is kept here beside the engine's transcript, and browsers that show the thread are told to load it. A part can be marked to reach the agent once, with the user's next message.

Consumes:
- Table `thread_ui_parts`, whose rows depend on a registered agent thread
- Parts posted by genai-host with secrets already masked; nothing is masked here

Provides:
- A thread's parts, oldest first, and the newest version of a widget
- Parts waiting for the next send, each handed out once, and again only after a failed send gave it back
- A stream of thread ids that got a part, on any backend worker

Invariants:
- Parts are never items of the engine's transcript
- A mark `contextPending: true` in the content is cleared by a single UPDATE, so only one of several workers gets each part
- A widget has one part per version, and the newest one counts
- This module is the only reader and writer of `thread_ui_parts`

State:
- Parts in PostgreSQL; additions are announced on the channel `thread_ui_parts`, payload the thread id

Facts:
- The content is stored as jsonb, which refuses text with a NUL character: adding a part replaces each NUL by U+FFFD, at any depth and in keys
- A widget's script error is cleaned the same way before it is compared with the stored ones, else a repeated one would count as new
- Script errors of a widget are limited to 3 distinct messages per version, 500 characters each: a page failing in a loop must not fill the agent's context
- A failed send must give taken parts back through `restore_pending_context`, or the agent never sees them
- Taking or restoring the mark announces no change; only added parts do
- The notification iterator must be closed before its connection, else closing hangs on the connection's lock
- Callers check thread ownership themselves
- The table's column `tool_call_id` is neither written nor read; it stays so that a rollback still works

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/thread_owners.py`](thread_owners.py.md)

## Imported by

- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/backend/routes/threads.py`](../backend/routes/threads.py.md)
- [`src/backend/routes/tool_server.py`](../backend/routes/tool_server.py.md)
- [`src/backend/thread_feed.py`](../backend/thread_feed.py.md)
- [`src/lib/thread_sends.py`](thread_sends.py.md)
- [`src/lib/thread_shell.py`](thread_shell.py.md)
- [`src/lib/thread_workspaces.py`](thread_workspaces.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UiPart`](#interface-UiPart) | class | ×5 | ×12 | One tool call's output for people. | `src/lib/thread_ui_parts.py:47-53` |
| [`ThreadUiParts`](#interface-ThreadUiParts) | class | ×4 | ×8 | The UI-only parts of every thread; callers check thread ownership themselves (`lib.thread_owners`). | `src/lib/thread_ui_parts.py:69-169` |
| [`PENDING_CONTEXT_KEY`](#interface-PENDING_CONTEXT_KEY) | constant | ×1 | ×1 |  | `src/lib/thread_ui_parts.py:36` |
| [`WIDGET_ERROR_TOOL`](#interface-WIDGET_ERROR_TOOL) | constant | ×1 | ×1 |  | `src/lib/thread_ui_parts.py:38` |
| [`CHANNEL`](#interface-CHANNEL) | constant | ×0 | ×0 |  | `src/lib/thread_ui_parts.py:35` |
| [`MAX_ERRORS_PER_WIDGET_VERSION`](#interface-MAX_ERRORS_PER_WIDGET_VERSION) | constant | ×0 | ×0 |  | `src/lib/thread_ui_parts.py:40` |
| [`MAX_WIDGET_ERROR_LENGTH`](#interface-MAX_WIDGET_ERROR_LENGTH) | constant | ×0 | ×0 |  | `src/lib/thread_ui_parts.py:41` |
| [`WIDGET_TOOL`](#interface-WIDGET_TOOL) | constant | ×0 | ×0 |  | `src/lib/thread_ui_parts.py:37` |

<a id="interface-UiPart"></a>

**`UiPart`** · `src/lib/thread_ui_parts.py:47-53` · class · ×5 files · ×12 uses

```python
class UiPart
```

One tool call's output for people.

<a id="interface-ThreadUiParts"></a>

**`ThreadUiParts`** · `src/lib/thread_ui_parts.py:69-169` · class · ×4 files · ×8 uses

```python
class ThreadUiParts
```

The UI-only parts of every thread; callers check thread ownership themselves (`lib.thread_owners`).

<a id="interface-PENDING_CONTEXT_KEY"></a>

**`PENDING_CONTEXT_KEY`** · `src/lib/thread_ui_parts.py:36` · constant · ×1 files · ×1 uses

```python
PENDING_CONTEXT_KEY
```

<a id="interface-WIDGET_ERROR_TOOL"></a>

**`WIDGET_ERROR_TOOL`** · `src/lib/thread_ui_parts.py:38` · constant · ×1 files · ×1 uses

```python
WIDGET_ERROR_TOOL
```

<a id="interface-CHANNEL"></a>

**`CHANNEL`** · `src/lib/thread_ui_parts.py:35` · constant · ×0 files · ×0 uses

```python
CHANNEL
```

<a id="interface-MAX_ERRORS_PER_WIDGET_VERSION"></a>

**`MAX_ERRORS_PER_WIDGET_VERSION`** · `src/lib/thread_ui_parts.py:40` · constant · ×0 files · ×0 uses

```python
MAX_ERRORS_PER_WIDGET_VERSION
```

<a id="interface-MAX_WIDGET_ERROR_LENGTH"></a>

**`MAX_WIDGET_ERROR_LENGTH`** · `src/lib/thread_ui_parts.py:41` · constant · ×0 files · ×0 uses

```python
MAX_WIDGET_ERROR_LENGTH
```

<a id="interface-WIDGET_TOOL"></a>

**`WIDGET_TOOL`** · `src/lib/thread_ui_parts.py:37` · constant · ×0 files · ×0 uses

```python
WIDGET_TOOL
```
