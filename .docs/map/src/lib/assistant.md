# `src/lib/assistant`

Gives the plain chat its tools, such as web search, research and plots, and the sandbox they run code in.

This is for chats with a language model, as opposed to agent threads, which run in the agent engine. A turn may call at most one tool and then answers with its result; the package also releases what deleted chats leave behind.

## Parent

- [`src/lib/`](../lib.md)

## Contents

| Name                                                                | Description |
| ------------------------------------------------------------------- | --- |
| [`__init__.py`](assistant/__init__.py.md)                           | ? |
| [`agent_sandbox_adapter.py`](assistant/agent_sandbox_adapter.py.md) | Lets async backend code run commands and scripts in the blocking native sandbox. |
| [`chat_cleanup.py`](assistant/chat_cleanup.py.md)                   | Release what deleted chats leave behind once a store deletion committed: uploads, derived data, sandbox state. |
| [`image_paths.py`](assistant/image_paths.py.md)                     | Loads the images a user uploaded to a chat so they can be sent along with a prompt. |
| [`non_user_prompts.py`](assistant/non_user_prompts.py.md)           | System prompts the backend uses itself: study mind maps, Mermaid diagrams and text recognition from images. |
| [`plot_image.py`](assistant/plot_image.py.md)                       | Still images of visuals: a Plotly figure as the PNG an agent checks it by or the PDF for a LaTeX document, a diagram as… |
| [`plots.py`](assistant/plots.py.md)                                 | Draw a Plotly figure from a Python script an agent wrote, in the disposable sandbox. |
| [`pyproject.toml`](assistant/pyproject.toml.md)                     | ? |
| [`research.py`](assistant/research.py.md)                           | Configure and execute GPT-Researcher runs, its chat models served by genai-host's gateway. |
| [`sandbox_plot.py`](assistant/sandbox_plot.py.md)                   | Create interactive Plotly figures through the fast or persistent sandbox path. |
| [`sandbox_service.py`](assistant/sandbox_service.py.md)             | Coordinate workspace snapshots and durable rich sandbox outputs. |
| [`tool_context.py`](assistant/tool_context.py.md)                   | Request-owned settings and dependencies handed to one built-in tool call. |
| [`toolcalling.py`](assistant/toolcalling.py.md)                     | Runs a chat turn in which the model may call at most one tool and then answers with its result. |
| [`tools.py`](assistant/tools.py.md)                                 | Bind Gigachad's built-in tools to the generic one-call runtime. |
| [`web_search.py`](assistant/web_search.py.md)                       | Retrieve citation-ready web evidence from the Brave LLM-context API for the chat's `web_search` tool… |

## Imports from

- [`src/`](../../src.md)
- [`src/lib/content/`](content.md)
- [`src/lib/foundation/`](foundation.md)
- [`src/lib/model_access/`](model_access.md)
- [`src/lib/storage/`](storage.md)

## Imported by

- [`scripts/`](../../scripts.md)
- [`src/backend/routes/`](../backend/routes.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatCleanup`](assistant/chat_cleanup.py.md#interface-ChatCleanup) | class | ×3 | ×6 | Runs a chat-deleting store call, then releases what it deleted and clears each deleted chat's sandbox state. | `src/lib/assistant/chat_cleanup.py:13-39` |
| [`PLOTLY_MEDIA_TYPE`](assistant/sandbox_service.py.md#interface-PLOTLY_MEDIA_TYPE) | constant | ×2 | ×2 |  | `src/lib/assistant/sandbox_service.py:54` |
| [`SandboxRunner`](assistant/agent_sandbox_adapter.py.md#interface-SandboxRunner) | class | ×2 | ×3 |  | `src/lib/assistant/agent_sandbox_adapter.py:15-18` |
| [`SandboxService`](assistant/sandbox_service.py.md#interface-SandboxService) | class | ×2 | ×4 | Architecture & Behavior. | `src/lib/assistant/sandbox_service.py:170-514` |
| [`AgentSandboxRunnerAdapter`](assistant/agent_sandbox_adapter.py.md#interface-AgentSandboxRunnerAdapter) | class | ×1 | ×1 | Bridge one application-lifetime native sandbox into asyncio. | `src/lib/assistant/agent_sandbox_adapter.py:21-37` |
| [`PlotFailed`](assistant/plots.py.md#interface-PlotFailed) | class | ×1 | ×1 | The script failed or printed no figure; the message says why. | `src/lib/assistant/plots.py:66-67` |
| [`PlotImageFailed`](assistant/plot_image.py.md#interface-PlotImageFailed) | class | ×1 | ×1 | The figure could not be drawn as an image; the message says why. | `src/lib/assistant/plot_image.py:70-71` |
| [`SYS_OCR_TEXT_EXTRACTION`](assistant/non_user_prompts.py.md#interface-SYS_OCR_TEXT_EXTRACTION) | constant | ×1 | ×1 |  | `src/lib/assistant/non_user_prompts.py:57-77` |
| [`SandboxRuntimeState`](assistant/sandbox_service.py.md#interface-SandboxRuntimeState) | class | ×1 | ×1 | Per-slot locks and the asset lock of this process. | `src/lib/assistant/sandbox_service.py:106-112` |
| [`ToolContext`](assistant/tool_context.py.md#interface-ToolContext) | class | ×1 | ×1 | Provide one tool call with request-owned dependencies. | `src/lib/assistant/tool_context.py:31-43` |
| [`ToolOptions`](assistant/tool_context.py.md#interface-ToolOptions) | class | ×1 | ×2 | Hold the per-request settings the browser already owns. | `src/lib/assistant/tool_context.py:16-27` |
| [`resolve_chat_image_paths`](assistant/image_paths.py.md#interface-resolve_chat_image_paths) | function | ×1 | ×1 | Load the named uploads, optionally downscaled to 2048 tokens. | `src/lib/assistant/image_paths.py:81-93` |
| [`resolve_sandbox_prompt_images`](assistant/image_paths.py.md#interface-resolve_sandbox_prompt_images) | function | ×1 | ×1 | Read the named image uploads for the workspace agent, which refuses two images of one filename. | `src/lib/assistant/image_paths.py:70-78` |
| [`stream_chat_with_tools`](assistant/tools.py.md#interface-stream_chat_with_tools) | function | ×1 | ×1 | Stream one optional tool call and the answer, each call bound to *context* with its id. | `src/lib/assistant/tools.py:251-270` |

**`ChatCleanup`** · `src/lib/assistant/chat_cleanup.py:13-39` · class · ×3 files · ×6 uses

```python
class ChatCleanup
```

Runs a chat-deleting store call, then releases what it deleted and clears each deleted chat's sandbox state.

**`PLOTLY_MEDIA_TYPE`** · `src/lib/assistant/sandbox_service.py:54` · constant · ×2 files · ×2 uses

```python
PLOTLY_MEDIA_TYPE
```

**`SandboxRunner`** · `src/lib/assistant/agent_sandbox_adapter.py:15-18` · class · ×2 files · ×3 uses

```python
class SandboxRunner(Protocol)
```

**`SandboxService`** · `src/lib/assistant/sandbox_service.py:170-514` · class · ×2 files · ×4 uses

```python
class SandboxService
```

Architecture & Behavior.

Invocation:
    Materialize Gigachad workspace bytes, then call the native sandbox seam.
Persistence:
    Persist a run's workspace snapshot, outputs and record when it returns.
Safety:
    Contain native failures, remove restore files, and release every native run.

**`AgentSandboxRunnerAdapter`** · `src/lib/assistant/agent_sandbox_adapter.py:21-37` · class · ×1 files · ×1 uses

```python
class AgentSandboxRunnerAdapter
```

Bridge one application-lifetime native sandbox into asyncio.

**`PlotFailed`** · `src/lib/assistant/plots.py:66-67` · class · ×1 files · ×1 uses

```python
class PlotFailed(Exception)
```

The script failed or printed no figure; the message says why.

**`PlotImageFailed`** · `src/lib/assistant/plot_image.py:70-71` · class · ×1 files · ×1 uses

```python
class PlotImageFailed(Exception)
```

The figure could not be drawn as an image; the message says why.

**`SYS_OCR_TEXT_EXTRACTION`** · `src/lib/assistant/non_user_prompts.py:57-77` · constant · ×1 files · ×1 uses

```python
SYS_OCR_TEXT_EXTRACTION
```

**`SandboxRuntimeState`** · `src/lib/assistant/sandbox_service.py:106-112` · class · ×1 files · ×1 uses

```python
class SandboxRuntimeState
```

Per-slot locks and the asset lock of this process.

**`ToolContext`** · `src/lib/assistant/tool_context.py:31-43` · class · ×1 files · ×1 uses

```python
class ToolContext
```

Provide one tool call with request-owned dependencies.

**`ToolOptions`** · `src/lib/assistant/tool_context.py:16-27` · class · ×1 files · ×2 uses

```python
class ToolOptions(BaseModel)
```

Hold the per-request settings the browser already owns.

**`resolve_chat_image_paths`** · `src/lib/assistant/image_paths.py:81-93` · function · ×1 files · ×1 uses

```python
def resolve_chat_image_paths(
    chat_id: str,
    slug: str | None,
    images: list[str],
    downscale: bool,
    assets: AssetStore,
) -> list[bytes | str]
```

Load the named uploads, optionally downscaled to 2048 tokens.

**`resolve_sandbox_prompt_images`** · `src/lib/assistant/image_paths.py:70-78` · function · ×1 files · ×1 uses

```python
def resolve_sandbox_prompt_images(chat_id: str, slug: str | None, images: list[str], assets: AssetStore) -> tuple[PromptImage, ...]
```

Read the named image uploads for the workspace agent, which refuses two images of one filename.

**`stream_chat_with_tools`** · `src/lib/assistant/tools.py:251-270` · function · ×1 files · ×1 uses

```python
def stream_chat_with_tools(
    context: ToolContext,
    *,
    system_prompt: str,
    enabled: list[str],
    **kwargs: Any,  # noqa: ANN401 - completion options pass through to the provider
) -> AsyncGenerator[tuple[str, Any], None]
```

Stream one optional tool call and the answer, each call bound to *context* with its id.
