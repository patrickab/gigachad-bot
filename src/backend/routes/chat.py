"""The plain chat's completion route: one SSE turn, with the tools the request enables or none.

- Works with `lib.assistant.chat_tools` (tools), `lib.assistant.chat_skills` (`$<name>` calls), `lib.assistant.image_paths` (uploads)
  and `backend.http_plumbing` (SSE)
- Tool names nobody offers, which open tabs of an older version still send, are ignored
- A turn with `draws_diagrams` is told what the chat can draw (`templates/thread/diagrams.md`, the agents' own text). The editor's
  assistants leave it out: their replies go into the document as they are
"""

import asyncio
from functools import cache
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from backend.http_plumbing import sse_tool_event_stream, stream_completion
from backend.identity import RequestIdentity, get_request_identity
from config import TEMPLATES
from lib.assistant.chat_skills import CHAT_SKILLS, called_skill
from lib.assistant.chat_tools import ChatTools, ToolOptions, offered_tools, stream_chat_with_tools
from lib.assistant.image_paths import resolve_chat_image_paths
from lib.assistant.sandbox_files import SandboxFiles
from lib.model_access import completions, pi_models, reasoning_levels
from lib.storage.asset_store import AssetStore

from .deps import (
    get_asset_store,
    get_model_defaults,
    get_sandbox_files,
)

router = APIRouter(prefix="/api", tags=["chat"])


@cache
def _drawing_prompt() -> str:
    return (TEMPLATES / "thread" / "diagrams.md").read_text().strip()


class ChatSkillEntry(BaseModel):
    name: str
    description: str


@router.get("/chat/skills", dependencies=[Depends(get_request_identity)])
def get_chat_skills() -> list[ChatSkillEntry]:
    """The skills a message calls by opening with `$<name>`."""
    return [ChatSkillEntry(name=skill.name, description=skill.description) for skill in CHAT_SKILLS]


@router.get("/chat/tools")
async def get_chat_tools(identity: Annotated[RequestIdentity, Depends(get_request_identity)]) -> list[str]:
    """The names of the tools this login's chats may enable: genai-host's list (`chatTools.ts`)."""
    return [tool.name for tool in await offered_tools(has_host_access=identity.has_host_access)]


class ChatRequest(BaseModel):
    model: str
    chat_id: str
    user_msg: str
    system_prompt: str = ""
    reasoning_effort: str | None = None
    img_paths: list[str] = []
    """Storage keys of chat uploads (`attachment/...`). A bare file name is an upload of this chat, as older clients send it."""
    downscale_images: bool = True
    messages: list[dict[str, str]] = []
    project_slug: str | None = None
    """Tool names the model may call this turn. Empty means a plain, tool-free completion."""
    tools: list[str] = []
    tool_options: ToolOptions = ToolOptions()
    draws_diagrams: bool = False
    """Whether the reply is shown where `mermaid` and `markmap` blocks are drawn as pictures."""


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
    files: Annotated[SandboxFiles, Depends(get_sandbox_files)],
    model_defaults: Annotated[dict[str, str], Depends(get_model_defaults)],
    identity: Annotated[RequestIdentity, Depends(get_request_identity)],
) -> EventSourceResponse:
    """Stream a completion as SSE, running the tool loop when `req.tools` is non-empty."""
    kwargs = reasoning_levels.effort_kwargs(req.reasoning_effort)
    # Upload reads and downscaling block, so they run off the event loop.
    img = await asyncio.to_thread(_resolve_images, req, assets)
    model, user_msg = req.model, req.user_msg
    system_prompt = req.system_prompt
    if req.draws_diagrams:
        system_prompt = "\n\n".join(filter(None, [system_prompt, _drawing_prompt()]))
    call = called_skill(req.user_msg)
    if call is not None:
        skill, user_msg = call
        if skill.needs_vision and img is None:
            # A model asked to read an image it did not get invents one.
            raise HTTPException(400, f"Attach the image that ${skill.name} should read to the same message.")
        system_prompt = skill.instructions
        if skill.needs_vision and not await asyncio.to_thread(pi_models.sees_images, model):
            model, kwargs = model_defaults["vision_model"], {}
    elif req.tools:
        sees_images = await asyncio.to_thread(pi_models.sees_images, model)
        return sse_tool_event_stream(
            stream_chat_with_tools(
                ChatTools(req.chat_id, req.tool_options, files, sees_images, identity.has_host_access),
                enabled=req.tools,
                model=model,
                user_msg=user_msg,
                history=req.messages,
                system_prompt=system_prompt,
                img=img,
                **kwargs,
            )
        )
    # Encoding undownscaled uploads as data URIs blocks too.
    messages = await asyncio.to_thread(completions.build_messages, user_msg, req.messages, system_prompt, img)
    return stream_completion(model, messages, **kwargs)
