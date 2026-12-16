# `src/backend/routes/chat.py`

?

## Directory

- [`src/backend/routes/`](../routes.md)

## Imports

- [`src/backend/http_plumbing.py`](../http_plumbing.py.md)
- [`src/backend/identity.py`](../identity.py.md)
- [`src/backend/routes/deps.py`](deps.py.md)
- [`src/lib/asset_store.py`](../../lib/asset_store.py.md)
- [`src/lib/completions.py`](../../lib/completions.py.md)
- [`src/lib/image_paths.py`](../../lib/image_paths.py.md)
- [`src/lib/memory_context.py`](../../lib/memory_context.py.md)
- [`src/lib/project_store.py`](../../lib/project_store.py.md)
- [`src/lib/reasoning_levels.py`](../../lib/reasoning_levels.py.md)
- [`src/lib/sandbox_service.py`](../../lib/sandbox_service.py.md)
- [`src/lib/tool_context.py`](../../lib/tool_context.py.md)
- [`src/lib/tools.py`](../../lib/tools.py.md)

## Imported by

- [`src/backend/server.py`](../server.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatRequest`](#interface-ChatRequest) | class | ×0 | ×0 |  | `src/backend/routes/chat.py:32-44` |
| [`chat`](#interface-chat) | function | ×0 | ×0 | Stream a completion as SSE, running the tool loop when `req.tools` is non-empty. | `src/backend/routes/chat.py:80-133` |
| [`logger`](#interface-logger) | constant | ×0 | ×0 |  | `src/backend/routes/chat.py:29` |
| [`router`](#interface-router) | constant | ×0 | ×0 |  | `src/backend/routes/chat.py:28` |

<a id="interface-ChatRequest"></a>

**`ChatRequest`** · `src/backend/routes/chat.py:32-44` · class · ×0 files · ×0 uses

```python
class ChatRequest(BaseModel)
```

<a id="interface-chat"></a>

**`chat`** · `src/backend/routes/chat.py:80-133` · function · ×0 files · ×0 uses

```python
async def chat(
    req: ChatRequest,
    assets: Annotated[AssetStore, Depends(get_asset_store)],
    sandbox_service: Annotated[SandboxService, Depends(get_sandbox_service)],
    model_defaults: Annotated[dict[str, str], Depends(get_model_defaults)],
    identity: Annotated[RequestIdentity, Depends(get_request_identity)],
    project_store: Annotated[ProjectStore, Depends(get_project_store)],
) -> EventSourceResponse
```

Stream a completion as SSE, running the tool loop when `req.tools` is non-empty.

<a id="interface-logger"></a>

**`logger`** · `src/backend/routes/chat.py:29` · constant · ×0 files · ×0 uses

```python
logger
```

<a id="interface-router"></a>

**`router`** · `src/backend/routes/chat.py:28` · constant · ×0 files · ×0 uses

```python
router
```
