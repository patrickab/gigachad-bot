"""HTTP boundary for per-project LikeC4 architecture workspaces.

A project's workspace is every ``.c4`` file under ``docs/architecture/`` of its linked
file mount (the file root named like the project) when that directory exists, else under
``graph/<slug>/`` in the database, nested folders included; LikeC4 merges them into
one model. The UI organises it as
systems (``backend/backend.c4``: one C4 system and its view) holding modules
(``backend/api.c4``: ``extend backend { api = container }``), plus saved views
in ``views/<id>.c4``. Saved positions are LikeC4 manual layouts under ``.likec4/``.

Writes go through ``lib/content/architecture_service.apply``: read -> C4 service -> commit,
retried when another edit committed first.
"""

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
    # Absolute directory of the sources on disk, which clients watch; null for a workspace in the database.
    folder: str | None
    # Per operation, what it created: an element id or a new file's path.
    created: list[str | None] = Field(default_factory=list)


class OperationsRequest(BaseModel):
    ops: list[dict[str, Any]] = Field(min_length=1)
    # The source file of the editing window; new top-level elements land there.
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

    # The project check and source reads block on Postgres or the mount, so they run off the event loop.
    snapshot = await asyncio.to_thread(read)
    return _response(store, (await c4_service.render(snapshot.sources, snapshot.snapshots)).model)


@router.post("/{slug}/ops", response_model=WorkspaceResponse)
async def apply_operations(
    slug: str,
    req: OperationsRequest,
    store: ArchitectureStore = Depends(get_architecture_store),
    projects: ProjectStore = Depends(get_project_store),
) -> WorkspaceResponse:
    """Model, view and layout edits (``{"op": "layout", ...}``), applied all or nothing. New files come
    from ``createSystem`` (``<id>/<id>.c4``: one system and its view; the first also declares the
    element kinds), ``createModule`` (beside its system, extending it with one container) and
    ``createView`` (an empty ``views/<id>.c4``); ``created`` holds their paths."""
    change = Change(req.ops, file=req.file)
    return await _apply(store, change, check_project=lambda: require_project(projects, slug))


@router.put("/{slug}/source", response_model=WorkspaceResponse)
async def write_source(file: SourceFile, store: ArchitectureStore = Depends(get_architecture_store)) -> WorkspaceResponse:
    """Hand edits must parse cleanly; the model is never saved in a state the diagram cannot show.
    Connections and view entries left naming an element the edit removed are dropped with it; any
    other name that does not resolve, like a typo, refuses the save.

    With a `base` the changes the source got since are merged in, 409 and nothing written when they touch the same lines."""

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
    """Deletes every ``path`` together (a system with its modules). Connections and view
    entries naming their elements go with them; it is refused only while the remaining
    files still need something else in them, e.g. the element kinds a ``specification`` declares.

    The layouts of views they declared go with them. Deleting the last file
    leaves an empty model.
    """

    def drop(sources: dict[str, str]) -> dict[str, str]:
        if missing := sorted(set(path) - set(sources)):
            raise ArchitectureNotFound(f"Source file not found: {missing[0]}")
        return {name: text for name, text in sources.items() if name not in path}

    change = Change([], edit=drop, strict=True, prune=True)
    return await _apply(store, change)
