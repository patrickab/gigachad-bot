"""Reading and editing a project's architecture model, through diagram operations or its `.c4` source files."""

import asyncio
from collections.abc import Callable
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field

from backend.http_plumbing import http_errors
from backend.routes.deps import get_architecture_store, get_project_store
from lib.content import architecture_service, c4_service
from lib.content.architecture_service import Change, require_project
from lib.content.architecture_workspace import ArchitectureError, ArchitectureNotFound, ArchitectureStore, Snapshot
from lib.content.c4_service import C4Model
from lib.content.project_store import ProjectStore
from lib.foundation.text_merge import TextMergeConflict, TextMergeError, text_over

router = APIRouter(prefix="/api/architecture", tags=["architecture"])

_CHANGED_MEANWHILE = "The source changed meanwhile in the same lines, so your text was not saved."


class WorkspaceResponse(BaseModel):
    model: C4Model
    # The directory of the sources on disk, null for a workspace in the database.
    folder: str | None
    # One entry per operation: the id of the element or the path of the file it created.
    created: list[str | None] = Field(default_factory=list)


class OperationsRequest(BaseModel):
    ops: list[dict[str, Any]] = Field(min_length=1)
    # The source file that new top-level elements go into.
    file: str | None = None


class SourceFile(BaseModel):
    """A hand edit of a source. `base` is the text it was made from; without it the source is overwritten unchecked."""

    path: str
    content: str
    base: str | None = None


class NewSourceFile(BaseModel):
    path: str
    content: str = ""


def _response(store: ArchitectureStore, model: C4Model, created: list[str | None] | None = None) -> WorkspaceResponse:
    folder = None if store.folder is None else str(store.folder)
    return WorkspaceResponse(model=model, folder=folder, created=created or [])


async def _apply(store: ArchitectureStore, change: Change, check_project: Callable[[], None] | None = None) -> WorkspaceResponse:
    result = await architecture_service.apply(store, change, check_project=check_project)
    return _response(store, result.model, result.created)


@router.get("/{slug}", response_model=WorkspaceResponse)
async def read_workspace(
    slug: str,
    store: ArchitectureStore = Depends(get_architecture_store),
    projects: ProjectStore = Depends(get_project_store),
) -> WorkspaceResponse:
    """The whole model; a project without an architecture yet has an empty one."""

    def read() -> Snapshot:
        require_project(projects, slug)
        return store.read(allow_empty=True)

    snapshot = await asyncio.to_thread(read)
    return _response(store, (await c4_service.render(snapshot.sources, snapshot.snapshots)).model)


@router.post("/{slug}/ops", response_model=WorkspaceResponse)
async def apply_operations(
    slug: str,
    req: OperationsRequest,
    store: ArchitectureStore = Depends(get_architecture_store),
    projects: ProjectStore = Depends(get_project_store),
) -> WorkspaceResponse:
    """Apply edits of the model, its views and layouts, all or nothing.

    `createSystem`, `createModule` and `createView` add a source file, whose path is in `created`.
    """
    change = Change(req.ops, file=req.file)
    return await _apply(store, change, check_project=lambda: require_project(projects, slug))


@router.put("/{slug}/source", response_model=WorkspaceResponse)
async def write_source(file: SourceFile, store: ArchitectureStore = Depends(get_architecture_store)) -> WorkspaceResponse:
    """Save a hand edit; one that does not parse is refused.

    - Connections and view entries naming an element the edit removed go with it. Any other unknown name refuses the save
    - With a `base`, changes the source got since are merged in; 409 when they touch the same lines
    """

    def save(sources: dict[str, str]) -> dict[str, str]:
        return {**sources, file.path: text_over(file.path, file.content, file.base, sources.get(file.path))}

    change = Change([], edit=save, strict=True, prune=True)
    with http_errors((TextMergeConflict, 409, _CHANGED_MEANWHILE), (TextMergeError, 500, None)):
        return await _apply(store, change)


@router.post("/{slug}/source", response_model=WorkspaceResponse)
async def create_source(
    slug: str,
    file: NewSourceFile,
    store: ArchitectureStore = Depends(get_architecture_store),
    projects: ProjectStore = Depends(get_project_store),
) -> WorkspaceResponse:
    """Add a source file as written (empty by default); it must parse."""

    def add(sources: dict[str, str]) -> dict[str, str]:
        if file.path in sources:
            raise ArchitectureError(f"{file.path} already exists")
        return {**sources, file.path: file.content}

    change = Change([], edit=add, strict=True)
    return await _apply(store, change, check_project=lambda: require_project(projects, slug))


@router.delete("/{slug}/source", response_model=WorkspaceResponse)
async def delete_source(
    path: Annotated[list[str], Query()], store: ArchitectureStore = Depends(get_architecture_store),
) -> WorkspaceResponse:
    """Delete every `path` together, with the connections, view entries and views that name their elements.

    Only the layouts of views that are gone afterwards are deleted.
    Refused while the remaining files need something else in them, such as the element kinds a `specification` declares.
    """

    def drop(sources: dict[str, str]) -> dict[str, str]:
        if missing := sorted(set(path) - set(sources)):
            raise ArchitectureNotFound(f"Source file not found: {missing[0]}")
        return {name: text for name, text in sources.items() if name not in path}

    change = Change([], edit=drop, strict=True, prune=True)
    return await _apply(store, change)
