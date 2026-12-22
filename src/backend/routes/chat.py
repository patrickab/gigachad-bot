"""The non-Pi chat's completion route: one SSE turn, plain or through the built-in tool loop.

- Tool names the catalog does not know (such as the retired `memory` toggle old clients still send) are never
  offered and never an error; `lib.tools` drops them
- Works with `lib.tools` (tool loop), `lib.image_paths` (uploads) and `backend.http_plumbing` (SSE)
"""

import asyncio
from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from backend.http_plumbing import sse_tool_event_stream, stream_completion
from backend.identity import RequestIdentity, get_request_identity
from lib import completions, reasoning_levels
from lib.asset_store import AssetStore
from lib.image_paths import resolve_chat_image_paths, resolve_sandbox_prompt_images
from lib.project_store import ProjectStore
from lib.sandbox_service import SandboxService
from lib.tool_context import ToolContext, ToolOptions
from lib.tools import stream_chat_with_tools

from .deps import (
    get_asset_store,
    get_model_defaults,
    get_project_store,
    get_sandbox_service,
)

router = APIRouter(prefix="/api", tags=["chat"])


class ChatRequest(BaseModel):
    model: str
    chat_id: str
    user_msg: str
    system_prompt: str = ""
    reasoning_effort: str | None = None
    img_paths: list[str] = []
    downscale_images: bool = True
    messages: list[dict[str, str]] = []
    project_slug: str | None = None
    """Tool names the model may call this turn. Empty means a plain, tool-free completion."""
    tools: list[str] = []
    tool_options: ToolOptions = ToolOptions()


def _resolve_images(req: ChatRequest, assets: AssetStore) -> list | None:
    paths = resolve_chat_image_paths(
        req.chat_id,
        req.project_slug,
        req.img_paths,
        req.downscale_images,
        assets=assets,
    )
    if not paths:
        return None
    return paths if len(paths) > 1 else paths[0]


@router.post("/chat")
async def chat(
    req: ChatRequest,
    assets: Annotated[AssetStore, Depends(get_asset_store)],
    sandbox_service: Annotated[SandboxService, Depends(get_sandbox_service)],
    model_defaults: Annotated[dict[str, str], Depends(get_model_defaults)],
    identity: Annotated[RequestIdentity, Depends(get_request_identity)],
    project_store: Annotated[ProjectStore, Depends(get_project_store)],
) -> EventSourceResponse:
    """Stream a completion as SSE, running the tool loop when `req.tools` is non-empty."""
    kwargs = reasoning_levels.effort_kwargs(req.reasoning_effort)

    def prepare() -> tuple[list | bytes | str | None, tuple]:
        img = _resolve_images(req, assets)
        prompt_images = (
            resolve_sandbox_prompt_images(req.chat_id, req.project_slug, req.img_paths, assets)
            if {"workspace_agent", "sandbox_plot"}.intersection(req.tools)
            else ()
        )
        return img, prompt_images

    # Upload reads and downscaling block, so they run off the event loop.
    img, prompt_images = await asyncio.to_thread(prepare)
    if req.tools:
        return sse_tool_event_stream(
            stream_chat_with_tools(
                ToolContext(
                    model=req.model,
                    opts=req.tool_options,
                    chat_id=req.chat_id,
                    sandbox_service=sandbox_service,
                    prompt_images=prompt_images,
                    small_model=model_defaults["small_model"],
                    history=tuple(req.messages),
                    user_msg=req.user_msg,
                    img=img,
                    vision_model=model_defaults["vision_model"],
                    project_slug=req.project_slug,
                    project_store=project_store,
                ),
                system_prompt=req.system_prompt,
                enabled=req.tools,
                host_access=identity.has_host_access,
                **kwargs,
            )
        )
    # Encoding undownscaled uploads as data URIs blocks too.
    messages = await asyncio.to_thread(completions.build_messages, req.user_msg, req.messages, req.system_prompt, img)
    return stream_completion(req.model, messages, **kwargs)
