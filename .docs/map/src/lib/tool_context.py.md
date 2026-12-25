# `src/lib/tool_context.py`

Defines what a built-in chat tool receives with each call: request settings, models and conversation.

The built-in chat tools, such as web search or charts, keep no settings of a request themselves. Everything they need from the current request, from the user's search and research settings to the sandbox service, travels in this one immutable object.

Consumes:
- Search and research settings sent by the browser with each request

Provides:
- Bounds on the research settings: depth 1 to 5, breadth 1 to 10

Invariants:
- A context is frozen: a call gets its own copy with its tool call id

Facts:
- No sandbox service means the sandbox is not configured; tools that need it must answer so instead of failing
- An empty vision model means none is set, and text extraction from an image falls back to the chat's model

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/sandbox_service.py`](sandbox_service.py.md)

## Imported by

- [`src/backend/routes/chat.py`](../backend/routes/chat.py.md)
- [`src/lib/sandbox_plot.py`](sandbox_plot.py.md)
- [`src/lib/tools.py`](tools.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolContext`](#interface-ToolContext) | class | ×3 | ×15 | Provide one tool call with request-owned dependencies. | `src/lib/tool_context.py:31-43` |
| [`ToolOptions`](#interface-ToolOptions) | class | ×1 | ×2 | Hold the per-request settings the browser already owns. | `src/lib/tool_context.py:16-27` |

<a id="interface-ToolContext"></a>

**`ToolContext`** · `src/lib/tool_context.py:31-43` · class · ×3 files · ×15 uses

```python
class ToolContext
```

Provide one tool call with request-owned dependencies.

<a id="interface-ToolOptions"></a>

**`ToolOptions`** · `src/lib/tool_context.py:16-27` · class · ×1 files · ×2 uses

```python
class ToolOptions(BaseModel)
```

Hold the per-request settings the browser already owns.
