# `src/lib/assistant/tool_context.py`

Request-owned settings and dependencies handed to one built-in tool call.

## Directory

- [`src/lib/assistant/`](../assistant.md)

## Imports

- [`src/lib/assistant/sandbox_service.py`](sandbox_service.py.md)

## Imported by

- [`src/backend/routes/chat.py`](../../backend/routes/chat.py.md)
- [`src/lib/assistant/sandbox_plot.py`](sandbox_plot.py.md)
- [`src/lib/assistant/tools.py`](tools.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolContext`](#interface-ToolContext) | class | ×3 | ×15 | Provide one tool call with request-owned dependencies. | `src/lib/assistant/tool_context.py:31-43` |
| [`ToolOptions`](#interface-ToolOptions) | class | ×1 | ×2 | Hold the per-request settings the browser already owns. | `src/lib/assistant/tool_context.py:16-27` |

<a id="interface-ToolContext"></a>

**`ToolContext`** · `src/lib/assistant/tool_context.py:31-43` · class · ×3 files · ×15 uses

```python
class ToolContext
```

Provide one tool call with request-owned dependencies.

<a id="interface-ToolOptions"></a>

**`ToolOptions`** · `src/lib/assistant/tool_context.py:16-27` · class · ×1 files · ×2 uses

```python
class ToolOptions(BaseModel)
```

Hold the per-request settings the browser already owns.
