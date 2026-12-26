"""`/api/files`: a chat's uploads: store one, parse several for attachment, delete one with what was derived from it.

- Upload storage and naming are `lib.content.attachments.ChatUploads`; deletion releases references through `lib.content.references`
"""

from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile

from backend.http_plumbing import http_errors
from backend.routes.deps import get_asset_store, get_references
from backend.routes.schemas import StatusResponse
from lib.content.attachments import AttachResult, ChatUploads
from lib.content.references import References, Released
from lib.storage.asset_store import AssetStore
from lib.storage.data_store import InvalidStorageKey

router = APIRouter(prefix="/api/files", tags=["files"])

# A filename that would leave the chat's upload prefix.
_INVALID_FILENAME = (InvalidStorageKey, 400, "Invalid filename")


@router.post("/upload", response_model=AttachResult)
def upload_file(
    file: Annotated[UploadFile, File()],
    chat_id: str = Query(...),
    slug: str | None = Query(default=None),
    overwrite: bool = Query(default=False),
    assets: AssetStore = Depends(get_asset_store),
) -> AttachResult:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")
    content = file.file.read()
    uploads = ChatUploads(assets, chat_id, slug)
    with http_errors(_INVALID_FILENAME):
        return uploads.store(file.filename, content, file.content_type or "application/octet-stream", overwrite=overwrite)


@router.post("/parse", response_model=list[AttachResult])
async def parse_attachments(
    filenames: Annotated[list[str], Query()],
    chat_id: str = Query(...),
    slug: str | None = Query(default=None),
    assets: AssetStore = Depends(get_asset_store),
) -> list[AttachResult]:
    with http_errors(_INVALID_FILENAME):
        return await ChatUploads(assets, chat_id, slug).parse(filenames)


@router.delete("/chat/{chat_id}/att/{filename:path}", response_model=StatusResponse)
def delete_single_file(
    chat_id: str,
    filename: str,
    slug: str | None = Query(default=None),
    assets: AssetStore = Depends(get_asset_store),
    references: References = Depends(get_references),
) -> dict[str, str]:
    """Delete an upload, then its library PDF copy, extraction and annotations unless still used."""
    uploads = ChatUploads(assets, chat_id, slug)
    with http_errors(_INVALID_FILENAME):
        key = uploads.stored_key(filename)
    if key is None:
        raise HTTPException(status_code=404, detail="File not found")
    references.release(Released(owned={key}))
    return {"status": "ok"}
