"""The memory window's REST surface: list, read and change the login's memory-store root through `memory_store.store`.

- Handlers answer the library's dicts; their `response_model`s mirror `lib/domain/memory.ts`. `error` of a listed
  memory and `id` of an op result appear only when the library sets them, so those routes use `response_model_exclude_unset`
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from memory_store import store
from memory_store.paths import inside_root, is_document, split_path, store_dir, target_file
from pydantic import BaseModel, Field, JsonValue, RootModel

from backend.identity import RequestIdentity, get_request_identity
from lib.memory_context import memory_root

if TYPE_CHECKING:
    from collections.abc import Iterator

router = APIRouter(prefix="/api/memory", tags=["memory"])

_NOT_FOUND_CODES = frozenset({"not_found", "memory_store_missing"})
_FACT_FIELDS = ("id", "text", "created", "updated")


def get_memory_root(identity: Annotated[RequestIdentity, Depends(get_request_identity)]) -> Path:
    return memory_root(identity.user_id, identity.has_host_access)


MemoryRootDep = Annotated[Path, Depends(get_memory_root)]


class MemoryApplyRequest(BaseModel):
    memory_store: str
    ops: list[dict[str, Any]]


class MemoryEntry(BaseModel):
    """A memory in a listing; `error` is set only for a file the store could not read."""

    path: str
    description: str
    facts: int
    updated: str | None
    error: Literal["corrupt"] | None = None


class DocumentEntry(BaseModel):
    path: str
    bytes: int
    modified: str


class MemoryListing(BaseModel):
    memory_stores: list[str]
    directories: list[str]
    memories: list[MemoryEntry]
    documents: list[DocumentEntry]


class Fact(BaseModel):
    id: str
    text: str
    created: str | None
    updated: str | None


class MemoryFacts(BaseModel):
    kind: Literal["memory"]
    description: str
    facts: list[Fact]


class MemoryDocument(BaseModel):
    kind: Literal["document"]
    text: str


class MemoryRead(RootModel[Annotated[MemoryFacts | MemoryDocument, Field(discriminator="kind")]]):
    pass


class MemoryOpSuccess(BaseModel):
    """`id` is set only for add and update: the new fact's id."""

    ok: Literal[True]
    op: Literal["add", "update", "retire", "describe", "write_doc"]
    path: str
    id: str | None = None


class MemoryOpFailure(BaseModel):
    """`op` and `path` echo the request's values as sent, so a malformed op still gets its failure."""

    ok: Literal[False]
    op: JsonValue
    path: JsonValue
    error: str
    message: str


class MemoryOpResult(RootModel[MemoryOpSuccess | MemoryOpFailure]):
    pass


class MemoryApplyResult(BaseModel):
    results: list[MemoryOpResult]


@contextmanager
def _store_errors() -> Iterator[None]:
    """`MemoryStoreError` as 404 (missing memory_store or entry) or 400, the detail `{code, message}`."""
    try:
        yield
    except store.MemoryStoreError as exc:
        status = 404 if exc.code in _NOT_FOUND_CODES else 400
        raise HTTPException(status_code=status, detail={"code": exc.code, "message": exc.message}) from exc


def _read_document(root: Path, memory_store: str, path: str) -> str:
    """A document's text, held to the root like the library's reads: a symlink out of it is `invalid_path`."""
    file = inside_root(root, target_file(store_dir(root, memory_store), split_path(path)))
    try:
        return file.read_text(encoding="utf-8")
    except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
        raise store.MemoryStoreError("not_found", f"no document {path}") from None


# Plain `def` routes: FastAPI runs them in its thread pool, so the blocking file I/O stays off the event loop.
@router.get("/list", response_model=MemoryListing, response_model_exclude_unset=True)
def list_memories(root: MemoryRootDep, memory_store: str = "", path: str = "") -> dict:
    with _store_errors():
        return store.list_memories(memory_store, path, root=root)


@router.get("/read", response_model=MemoryRead)
def read_memory(root: MemoryRootDep, memory_store: str, path: str) -> dict:
    with _store_errors():
        if is_document(path):
            return {"kind": "document", "text": _read_document(root, memory_store, path)}
        memory = store.read_memory(memory_store, path, root=root)
    facts = [{key: fact.get(key) for key in _FACT_FIELDS} for fact in memory["facts"]]
    return {"kind": "memory", "description": memory["description"], "facts": facts}


@router.post("/apply", response_model=MemoryApplyResult, response_model_exclude_unset=True)
def apply_memory_ops(req: MemoryApplyRequest, root: MemoryRootDep) -> dict:
    with _store_errors():
        return {"results": store.apply_memory_ops(req.memory_store, req.ops, root=root)}
