# `src/backend/routes/chat.py`

Streams one reply of the app's plain model chat, with or without the built-in tools.

This serves the chat that talks to a model directly, not the agent threads run by Pi. The browser sends the message with the earlier conversation and the tools it allows; the answer streams back as server-sent events.

Consumes:
- The conversation from the request: this route reads no history from the store.
- Uploaded images of any of the user's chats, named by storage key, or by bare file name for the open chat.
- The user's default vision model, which the tool loop is given.

Provides:
- A plain completion stream when `tools` is empty, the tool loop's event stream otherwise.

Facts:
- Tool names the catalog does not know are dropped silently: older clients still send the retired `memory` toggle.
- Prompt images for the sandbox are resolved only when `workspace_agent` or `sandbox_plot` is enabled.
- Reading and downscaling images block, so they run off the event loop. Encoding images sent without downscaling does so in a plain completion; the tool loop encodes them on the event loop.

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/lib/assistant/image_paths.py`](../../lib/assistant/image_paths.py.md)
- [`src/lib/assistant/sandbox_service.py`](../../lib/assistant/sandbox_service.py.md)
- [`src/lib/assistant/tool_context.py`](../../lib/assistant/tool_context.py.md)
- [`src/lib/assistant/tools.py`](../../lib/assistant/tools.py.md)
- [`src/lib/model_access/completions.py`](../../lib/model_access/completions.py.md)
- [`src/lib/model_access/reasoning_levels.py`](../../lib/model_access/reasoning_levels.py.md)
- [`src/lib/storage/asset_store.py`](../../lib/storage/asset_store.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatRequest`](#interface-ChatRequest) | class | ×0 | ×0 |  | `src/backend/routes/chat.py:32-45` |
| [`chat`](#interface-chat) | function | ×0 | ×0 | Stream a completion as SSE, running the tool loop when `req.tools` is non-empty. | `src/backend/routes/chat.py:62-103` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/chat.py:29` |

<a id="interface-ChatRequest"></a>

**`ChatRequest`** · `src/backend/routes/chat.py:32-45` · class · ×0 files · ×0 uses

```python
class ChatRequest(BaseModel)
```

<a id="interface-chat"></a>

**`chat`** · `src/backend/routes/chat.py:62-103` · function · ×0 files · ×0 uses

```python
async def chat(
    req: ChatRequest,
    assets: Annotated[AssetStore, Depends(get_asset_store)],
    sandbox_service: Annotated[SandboxService, Depends(get_sandbox_service)],
    model_defaults: Annotated[dict[str, str], Depends(get_model_defaults)],
) -> EventSourceResponse
```

Stream a completion as SSE, running the tool loop when `req.tools` is non-empty.

<a id="interface-router"></a>

**`router`** · `src/backend/routes/chat.py:29` · constant · ×0 files · ×0 uses

```python
router
```
