"""Request and response models shared across routes."""

from pathlib import Path
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from lib.content.canvas_store import Entity, MutationKind
from lib.content.document_library import document_meta
from lib.host_files.file_walk import build_tree


class StatusResponse(BaseModel):
    """An acknowledgement, always `{"status": "ok"}`."""

    status: str


class OkResponse(BaseModel):
    """An acknowledgement, always `{"ok": true}`."""

    ok: bool


class ChatSnapshot(BaseModel):
    """A chat as the client saves it, whether into the history or into a project tab.

    With `expected_revision` the save is refused (412) unless the stored chat still has that revision.
    """

    messages: list[dict[str, Any]] = []
    chat_id: str | None = None
    title: str | None = None
    usage: dict[str, int] | None = None
    expected_revision: str | None = None


class FileMeta(BaseModel):
    """A listed document. A folder entry (`mime` is `inode/directory`) carries `children`, its file tree."""

    path: str
    name: str
    mime: str
    children: list[dict[str, Any]] | None = None


def file_meta(path: str | Path, **override: str) -> FileMeta:
    """The API description of *path*, with any `path`/`name`/`mime` field replaced by *override*."""
    return FileMeta(**{**document_meta(path), **override})


def folder_meta(path: str | Path, name: str) -> FileMeta:
    """The API description of the folder entry *path* shown as *name*, with the tree of its files."""
    return FileMeta(**{**document_meta(path), "name": name, "mime": "inode/directory", "children": build_tree(path)})


class FileListResponse(BaseModel):
    documents: list[FileMeta]


class FileContent(BaseModel):
    path: str
    content: str


class RootFileWrite(FileContent):
    """A save of a mounted file. `base` is the text it was made from; without it the file is overwritten unchecked."""

    base: str | None = None


class RootFileWritten(OkResponse):
    """`content` is the text the file holds now, null when that is the text the save sent."""

    content: str | None = None


class RootFile(BaseModel):
    """A file under a file root, or a worktree checkout named by its branch."""

    path: str
    name: str


class CanvasMutationRequest(BaseModel):
    mutationId: UUID
    kind: MutationKind
    entity: Entity
    id: str = Field(min_length=1)
    value: dict[str, Any] | None = None


class CanvasMutationBatchRequest(BaseModel):
    mutations: list[CanvasMutationRequest]


class CanvasRevision(BaseModel):
    revision: int


class CanvasDocument(BaseModel):
    """The canonical v1 canvas (`lib.content.canvas_store.canonical_snapshot`); its entities stay as the client stored them."""

    version: Literal[1]
    viewport: dict[str, Any] | None = None
    frames: list[dict[str, Any]]
    strokes: list[dict[str, Any]]
    attachments: list[dict[str, Any]]
    texts: list[dict[str, Any]]


class CanvasSnapshot(BaseModel):
    revision: int
    document: CanvasDocument
