"""Project routes: the catalog, a project's kanban cards and its chat tabs."""

from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict

from backend.http_plumbing import http_errors
from backend.identity import RequestIdentity, get_request_identity
from backend.routes.deps import get_chat_cleanup, get_file_roots, get_project_store
from backend.routes.schemas import ChatSnapshot, StatusResponse
from lib.assistant.chat_cleanup import ChatCleanup
from lib.content.project_store import ProjectStore, may_move_project_folders
from lib.host_files.file_roots import FileRoots
from lib.host_programs import plugins
from lib.storage.postgres_pool import get_postgres_pool

router = APIRouter(prefix="/api/projects", tags=["projects"])

_PROJECT_NOT_FOUND = (FileNotFoundError, 404, "Project not found")


class CreateProjectRequest(BaseModel):
    name: str


class AddCardRequest(BaseModel):
    title: str
    description: str = ""
    state: str = "backlog"


class MoveCardRequest(BaseModel):
    state: str


class SaveTabRequest(ChatSnapshot):
    tab_name: str | None = None


class SavedTab(StatusResponse):
    # The saved chat's revision.
    revision: str


class UpdateProjectRequest(BaseModel):
    name: str | None = None
    archived: bool | None = None


class KanbanCard(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    title: str
    description: str
    state: str


class ProjectTab(BaseModel):
    """A chat tab of the project, `name` set by the user, `title` by the chat."""

    model_config = ConfigDict(extra="allow")

    filename: str
    name: str | None = None
    title: str | None = None


class ProjectListItem(BaseModel):
    name: str
    slug: str
    archived: bool
    linked_root: str | None
    # The linked folder, else the mounted folder named like the slug.
    folder: str | None
    tabs: list[ProjectTab]
    # Display names the project gives its files, by path.
    file_names: dict[str, str]


class ProjectList(BaseModel):
    projects: list[ProjectListItem]


class ProjectData(BaseModel):
    name: str
    slug: str
    kanban: list[KanbanCard]
    tabs: list[ProjectTab]
    linked_root: str | None


class UpdatedProject(BaseModel):
    name: str
    slug: str
    archived: bool


# Handlers that call the store are sync, so that a blocking call never runs on the event loop.
# Fields a stored tab lacks stay out of these answers.
@router.get("", response_model=ProjectList, response_model_exclude_unset=True)
def list_projects(
    store: ProjectStore = Depends(get_project_store), roots: FileRoots = Depends(get_file_roots)
) -> dict[str, Any]:
    return {"projects": store.list_projects(roots.roots())}


@router.get("/{slug}", response_model=ProjectData, response_model_exclude_unset=True)
def get_project(slug: str, store: ProjectStore = Depends(get_project_store)) -> dict[str, Any]:
    with http_errors(_PROJECT_NOT_FOUND):
        return store.get_project(slug)


@router.post("", response_model=ProjectData, response_model_exclude_unset=True)
def create_project(req: CreateProjectRequest, store: ProjectStore = Depends(get_project_store)) -> dict[str, Any]:
    with http_errors((ValueError, 400, None)):
        return store.create_project(req.name)


@router.patch("/{slug}", response_model=UpdatedProject)
def update_project(
    slug: str,
    req: UpdateProjectRequest,
    store: ProjectStore = Depends(get_project_store),
    identity: RequestIdentity = Depends(get_request_identity),
) -> dict[str, Any]:
    with http_errors(_PROJECT_NOT_FOUND, (ValueError, 400, None)):
        updated = store.update_project(slug, name=req.name, archived=req.archived)
    if updated["slug"] != slug and may_move_project_folders(
        get_postgres_pool(), slug, user_id=identity.user_id, has_host_access=identity.has_host_access,
    ):
        plugins.move_project(slug, updated["slug"])
    return updated


@router.delete("/{slug}", response_model=StatusResponse)
async def delete_project(
    slug: str,
    store: ProjectStore = Depends(get_project_store),
    cleanup: ChatCleanup = Depends(get_chat_cleanup),
) -> dict[str, str]:
    with http_errors(_PROJECT_NOT_FOUND):
        return await cleanup.after(lambda released: store.delete_project(slug, released=released))


@router.post("/{slug}/cards", response_model=KanbanCard)
def add_card(slug: str, req: AddCardRequest, store: ProjectStore = Depends(get_project_store)) -> dict[str, Any]:
    with http_errors(_PROJECT_NOT_FOUND):
        return store.add_card(slug, req.title, req.description, req.state)


@router.patch("/{slug}/cards/{card_id}", response_model=KanbanCard)
def move_card(
    slug: str,
    card_id: str,
    req: MoveCardRequest,
    store: ProjectStore = Depends(get_project_store),
) -> dict[str, Any]:
    with http_errors((FileNotFoundError, 404, None)):
        return store.update_card(slug, card_id, {"state": req.state})


@router.delete("/{slug}/cards/{card_id}", response_model=StatusResponse)
def delete_card(slug: str, card_id: str, store: ProjectStore = Depends(get_project_store)) -> dict[str, str]:
    with http_errors(_PROJECT_NOT_FOUND):
        return store.delete_card(slug, card_id)


@router.put("/{slug}/tabs/{filename:path}", response_model=SavedTab)
def save_project_tab(
    slug: str,
    filename: str,
    data: SaveTabRequest,
    store: ProjectStore = Depends(get_project_store),
) -> dict[str, str]:
    """Save a project's chat and its tab.

    409 when the file holds another chat or the stored chat cannot be read, 412 when it no longer has the expected revision.
    """
    with http_errors(_PROJECT_NOT_FOUND, (ValueError, 409, None)):
        return store.save_tab(slug, filename, data.model_dump())
