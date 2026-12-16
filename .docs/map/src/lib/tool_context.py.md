# `src/lib/tool_context.py`

Request-owned settings and dependencies handed to one built-in tool call.

## Directory

- [`src/lib/`](../lib.md)

## Imports

- [`src/lib/project_store.py`](project_store.py.md)
- [`src/lib/sandbox_service.py`](sandbox_service.py.md)

## Imported by

- [`src/backend/routes/chat.py`](../backend/routes/chat.py.md)
- [`src/lib/sandbox_plot.py`](sandbox_plot.py.md)
- [`src/lib/tools.py`](tools.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ToolContext`](#interface-ToolContext) | class | ×3 | ×20 | Provide one tool call with request-owned dependencies. | `src/lib/tool_context.py:34-52` |
| [`ToolOptions`](#interface-ToolOptions) | class | ×1 | ×2 | Hold the per-request settings the browser already owns. | `src/lib/tool_context.py:19-30` |

<a id="interface-ToolContext"></a>

**`ToolContext`** · `src/lib/tool_context.py:34-52` · class · ×3 files · ×20 uses

```python
class ToolContext
```

Provide one tool call with request-owned dependencies.

<a id="interface-ToolOptions"></a>

**`ToolOptions`** · `src/lib/tool_context.py:19-30` · class · ×1 files · ×2 uses

```python
class ToolOptions(BaseModel)
```

Hold the per-request settings the browser already owns.
