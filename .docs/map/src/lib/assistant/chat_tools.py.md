# `src/lib/assistant/chat_tools.py`

Offers the plain chat gigachad's tools for one turn and adds source citations and plot handling.

Consumes:
- genai-host's `POST /tools/chat`, which decides what a chat may call and supplies each tool's description and JSON schema
- The tool loop in toolcalling and the plot files store

Provides:
- A streamed turn with the enabled tools
- Web results labelled for citation; other tools' texts and images passed to the model as they are
- A draft plot the model never showed is shown after the answer; a failure there is only logged

Facts:
- The tool server's answer is one JSON document or one server-sent event; `structuredContent` carries what plots and search sources need
- A plot draft does not count against the call limit

## Directory

- [`src/lib/assistant/`](../assistant.md)

## Imports

- [`src/lib/assistant/toolcalling.py`](toolcalling.py.md)
- [`src/lib/model_access/genai_host.py`](../model_access/genai_host.py.md)

## Imported by

- [`src/backend/routes/chat.py`](../../backend/routes/chat.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatTools`](#interface-ChatTools) | class | ×1 | ×1 | Runs the tool calls of one turn. | `src/lib/assistant/chat_tools.py:120-224` |
| [`ToolOptions`](#interface-ToolOptions) | class | ×1 | ×2 |  | `src/lib/assistant/chat_tools.py:67-69` |
| [`offered_tools`](#interface-offered_tools) | function | ×1 | ×1 | Every tool a chat may call, fewer without host access. | `src/lib/assistant/chat_tools.py:95-101` |
| [`stream_chat_with_tools`](#interface-stream_chat_with_tools) | function | ×1 | ×1 | Stream the events of a turn that may call the *enabled* tools. | `src/lib/assistant/chat_tools.py:227-241` |
| [`CITATION_GUIDANCE`](#interface-CITATION_GUIDANCE) | constant | ×0 | ×0 |  | `src/lib/assistant/chat_tools.py:30-35` |
| [`ChatToolError`](#interface-ChatToolError) | class | ×0 | ×0 | The tool server refused the message itself, not a tool that failed. | `src/lib/assistant/chat_tools.py:72-73` |
| [`PlotFiles`](#interface-PlotFiles) | class | ×0 | ×0 | Stores what a chat shows of a plot and returns the stored file's key. | `src/lib/assistant/chat_tools.py:111-116` |
| [`TOOL_GUIDANCE`](#interface-TOOL_GUIDANCE) | constant | ×0 | ×0 |  | `src/lib/assistant/chat_tools.py:25-29` |
| [`UNSEEN_DRAFT`](#interface-UNSEEN_DRAFT) | constant | ×0 | ×0 |  | `src/lib/assistant/chat_tools.py:36-40` |
| [`list_tools`](#interface-list_tools) | function | ×0 | ×0 | The offered tools among *enabled*, whose unknown names are ignored. | `src/lib/assistant/chat_tools.py:104-108` |
| [`logger`](#interface-logger) | constant | ×0 | ×0 |  | `src/lib/assistant/chat_tools.py:23` |

<a id="interface-ChatTools"></a>

**`ChatTools`** · `src/lib/assistant/chat_tools.py:120-224` · class · ×1 files · ×1 uses

```python
class ChatTools
```

Runs the tool calls of one turn.

<a id="interface-ToolOptions"></a>

**`ToolOptions`** · `src/lib/assistant/chat_tools.py:67-69` · class · ×1 files · ×2 uses

```python
class ToolOptions(BaseModel)
```

<a id="interface-offered_tools"></a>

**`offered_tools`** · `src/lib/assistant/chat_tools.py:95-101` · function · ×1 files · ×1 uses

```python
async def offered_tools(chat_id: str = "", *, has_host_access: bool) -> list[Tool]
```

Every tool a chat may call, fewer without host access.

<a id="interface-stream_chat_with_tools"></a>

**`stream_chat_with_tools`** · `src/lib/assistant/chat_tools.py:227-241` · function · ×1 files · ×1 uses

```python
async def stream_chat_with_tools(
    tools: ChatTools,
    *,
    enabled: list[str],
    **turn: Any,  # noqa: ANN401 - the turn's fields pass through to the loop
) -> AsyncGenerator[tuple[str, Any], None]
```

Stream the events of a turn that may call the *enabled* tools.

<a id="interface-CITATION_GUIDANCE"></a>

**`CITATION_GUIDANCE`** · `src/lib/assistant/chat_tools.py:30-35` · constant · ×0 files · ×0 uses

```python
CITATION_GUIDANCE
```

<a id="interface-ChatToolError"></a>

**`ChatToolError`** · `src/lib/assistant/chat_tools.py:72-73` · class · ×0 files · ×0 uses

```python
class ChatToolError(RuntimeError)
```

The tool server refused the message itself, not a tool that failed.

<a id="interface-PlotFiles"></a>

**`PlotFiles`** · `src/lib/assistant/chat_tools.py:111-116` · class · ×0 files · ×0 uses

```python
class PlotFiles(Protocol)
```

Stores what a chat shows of a plot and returns the stored file's key.

<a id="interface-TOOL_GUIDANCE"></a>

**`TOOL_GUIDANCE`** · `src/lib/assistant/chat_tools.py:25-29` · constant · ×0 files · ×0 uses

```python
TOOL_GUIDANCE
```

<a id="interface-UNSEEN_DRAFT"></a>

**`UNSEEN_DRAFT`** · `src/lib/assistant/chat_tools.py:36-40` · constant · ×0 files · ×0 uses

```python
UNSEEN_DRAFT
```

<a id="interface-list_tools"></a>

**`list_tools`** · `src/lib/assistant/chat_tools.py:104-108` · function · ×0 files · ×0 uses

```python
async def list_tools(chat_id: str, enabled: list[str], *, has_host_access: bool) -> list[Tool]
```

The offered tools among *enabled*, whose unknown names are ignored.

<a id="interface-logger"></a>

**`logger`** · `src/lib/assistant/chat_tools.py:23` · constant · ×0 files · ×0 uses

```python
logger
```
