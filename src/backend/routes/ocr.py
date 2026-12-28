"""Streams the text and LaTeX a vision model reads out of an image."""

import asyncio

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from backend.http_plumbing import decode_image, stream_completion
from lib.assistant.non_user_prompts import SYS_OCR_TEXT_EXTRACTION
from lib.model_access import completions
from lib.model_access.model_provider_store import ModelProviderStore

from .deps import get_model_provider_store

router = APIRouter(prefix="/api", tags=["ocr"])


class OCRRequest(BaseModel):
    img_base64: str
    model: str = ""


@router.post("/ocr")
async def ocr(req: OCRRequest, store: ModelProviderStore = Depends(get_model_provider_store)) -> EventSourceResponse:
    """Stream the text and LaTeX of an image as SSE. Without `model` the user's default vision model reads it."""
    model = req.model or (await asyncio.to_thread(store.load_defaults))["vision_model"]
    messages = completions.build_messages(
        "Extract all text and LaTeX from this image.",
        system_prompt=SYS_OCR_TEXT_EXTRACTION,
        img=decode_image(req.img_base64),
    )
    return stream_completion(model, messages)
