"""Chat history routes: list, search, load, save, move, branch, merge and delete chats of the login.

- Every JSON route declares a response model mirroring `lib/domain/histories.ts`, so the OpenAPI schema types it
- The models never change the answer: stored dicts keep unknown keys (`extra="allow"`), and nothing is added
- Works with `lib.content.chat_store.ChatStore` (the shapes) and `lib.assistant.chat_cleanup.ChatCleanup` (deletions)
"""

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict

from backend.http_plumbing import http_errors
from backend.routes.deps import get_chat_cleanup, get_chat_store
from backend.routes.schemas import ChatSnapshot, StatusResponse
from lib.assistant.chat_cleanup import ChatCleanup
from lib.content.chat_store import ChatStore, ParentDiverged
from lib.storage.data_store import StorageConflictError

router = APIRouter(prefix="/api/chat-histories", tags=["histories"])


class MoveRequest(BaseModel):
    filename: str
    target_dir: str


class BranchRequest(BaseModel):
    parent_file: str
    branch_message_idx: int


class MergeRequest(BaseModel):
    child_file: str


class ChatHistoriesResponse(BaseModel):
    files: list[str]


class BranchChild(BaseModel):
    """A branch as its parent chat stores it."""

    model_config = ConfigDict(extra="allow")

    chat_id: str
    branch_message_idx: int


class BranchMeta(BaseModel):
    chat_id: str | None
    parent_id: str | None
    branch_message_idx: int | None
    children: list[BranchChild]
    # None when the chat's messages are malformed.
    qa_count: int | None
    # The parent went on past the branch point, so merging this branch is refused.
    has_parent_diverged: bool


class UnreadableChatMeta(BaseModel):
    """The empty branch meta of a chat whose body cannot be read."""

    model_config = ConfigDict(extra="forbid")


class ChatListing(BaseModel):
    historyFile: str
    projectSlug: str | None
    title: str
    updatedAt: str


class ChatListingsResponse(BaseModel):
    chats: list[ChatListing]


class ChatSearchMatch(BaseModel):
    qaIndex: int
    role: Literal["user", "assistant"]
    ordinal: int
    snippet: str


class ChatSearchHit(ChatListing):
    matches: list[ChatSearchMatch]


class ChatSearchResponse(BaseModel):
    hits: list[ChatSearchHit]


class ChatHistory(BaseModel):
    """A stored chat with the revision it was read at."""

    messages: list[dict[str, Any]]
    chat_id: str | None
    title: str | None
    usage: dict[str, Any] | None
    parent_id: str | None
    branch_message_idx: int | None
    children: list[BranchChild]
    revision: str
    filename: str


class SavedChat(StatusResponse):
    filename: str
    revision: str


class CascadeDeleted(StatusResponse):
    deleted: list[str]


class MovedChat(StatusResponse):
    new_path: str
    # The new path of every moved chat, descendants included, by its old one.
    new_paths: dict[str, str]


class CreatedBranch(StatusResponse):
    child_file: str
    chat_id: str


# Sync handlers: FastAPI runs them in its threadpool, so blocking store I/O for one request
# (e.g. the branch-meta scan) cannot stall a concurrent chat load on the event loop.
@router.get("", response_model=ChatHistoriesResponse)
def list_chat_histories(store: ChatStore = Depends(get_chat_store)) -> dict[str, list[str]]:
    return store.list_histories()


@router.get("/branch-meta", response_model=dict[str, BranchMeta | UnreadableChatMeta])
# Registered before `/{filename:path}` so the literal path is not captured as a filename
def get_branch_meta(store: ChatStore = Depends(get_chat_store)) -> dict[str, dict[str, Any]]:
    return store.get_branch_meta()


@router.get("/all", response_model=ChatListingsResponse)
# Registered before `/{filename:path}`, like `/branch-meta`
def list_all_chats(store: ChatStore = Depends(get_chat_store)) -> dict[str, list[dict[str, Any]]]:
    """Every chat of the login, project chats included, newest first."""
    return {"chats": store.list_all()}


@router.get("/search", response_model=ChatSearchResponse)
# Registered before `/{filename:path}`, like `/branch-meta`
def search_chats(
    q: str = Query("", max_length=200), limit: int = Query(20, ge=1, le=100), store: ChatStore = Depends(get_chat_store)
) -> dict[str, list[dict[str, Any]]]:
    """Chats whose question or answer text holds *q*, case-insensitive, at most *limit* of them, newest first."""
    if not q.strip():
        raise HTTPException(status_code=400, detail="Empty search query")
    return {"hits": store.search(q, limit)}


@router.get("/{filename:path}", response_model=ChatHistory)
def load_chat_history(filename: str, store: ChatStore = Depends(get_chat_store)) -> dict[str, Any]:
    data = store.load(filename)
    if data is None:
        raise HTTPException(status_code=404, detail="Chat history not found")
    return {**data, "filename": filename}


@router.put("/{filename:path}", response_model=SavedChat)
def save_chat_history(
    filename: str,
    data: ChatSnapshot | None = None,
    store: ChatStore = Depends(get_chat_store),
) -> dict[str, str]:
    """Save a chat: 409 when the file holds another chat, 412 when it no longer has the expected revision."""
    with http_errors((StorageConflictError, 412, None), (ValueError, 409, None)):
        return store.save(filename, data.model_dump() if data else None)


@router.delete("/cascade/{filename:path}", response_model=CascadeDeleted)
async def cascade_delete(
    filename: str,
    store: ChatStore = Depends(get_chat_store),
    cleanup: ChatCleanup = Depends(get_chat_cleanup),
) -> dict[str, Any]:
    """Delete a chat and all its descendant branches, purging uploads and sandbox state."""
    with http_errors((FileNotFoundError, 404, "Chat history not found")):
        return await cleanup.after(lambda released: store.cascade_delete(filename, released=released))


@router.delete("/{filename:path}", response_model=StatusResponse)
async def delete_chat_history(
    filename: str,
    store: ChatStore = Depends(get_chat_store),
    cleanup: ChatCleanup = Depends(get_chat_cleanup),
) -> dict[str, str]:
    with http_errors((FileNotFoundError, 404, "Chat history not found")):
        return await cleanup.after(lambda released: store.delete(filename, released=released))


@router.post("/move", response_model=MovedChat)
def move_history(req: MoveRequest, store: ChatStore = Depends(get_chat_store)) -> dict[str, Any]:
    with http_errors((FileNotFoundError, 404, "Source not found"), (ValueError, 400, None)):
        return store.move(req.filename, req.target_dir)


@router.post("/branch", response_model=CreatedBranch)
def create_branch(req: BranchRequest, store: ChatStore = Depends(get_chat_store)) -> dict[str, Any]:
    with http_errors((FileNotFoundError, 404, "Parent chat history not found"), (ValueError, 400, None)):
        return store.branch(req.parent_file, req.branch_message_idx)


@router.post("/merge", response_model=StatusResponse)
async def merge_branch(
    req: MergeRequest,
    store: ChatStore = Depends(get_chat_store),
    cleanup: ChatCleanup = Depends(get_chat_cleanup),
) -> dict[str, Any]:
    """Merge a branch back into its parent and delete the child, 409 when the parent diverged."""
    with http_errors((FileNotFoundError, 404, "Child chat history not found"), (ParentDiverged, 409, None), (ValueError, 400, None)):
        return await cleanup.after(lambda released: store.merge(req.child_file, released=released))
