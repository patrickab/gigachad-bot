"""Plugins of a project (`lib.host_programs.plugins`) for its pages.

Host access only, since a plugin's server runs with the user's rights.

- `GET /api/plugins` lists every project's plugins without running any code
- `GET .../page` answers the page's source, `POST .../actions/{action}` runs one action of `server.py`
- `WS .../live` stays open while a page is: it keeps the server running and reports
  `{"type": "changed"}` (read the data again) and `{"type": "reload"}` (the plugin's files changed, load the page again)
- Agents reach the same actions through genai-host, see `/api/internal/tools/plugins` in `tool_server`
"""

import asyncio
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, WebSocket
from pydantic import BaseModel, JsonValue
from starlette import status

from backend.http_plumbing import http_errors
from backend.identity import RequestIdentity, get_request_identity, host_access_only
from backend.plugin_service import PLUGIN_ERRORS, report_page
from backend.routes.deps import get_file_roots, get_project_store
from backend.websocket_origin import POLICY_VIOLATION, is_allowed_websocket, require_trusted_request
from lib.content.project_store import ProjectStore
from lib.foundation.upstream import UpstreamUnavailable
from lib.host_files.file_roots import FileRoots
from lib.host_files.project_folder import project_folder
from lib.host_programs import plugin_service, plugins
from lib.host_programs.plugins import PluginNotFound

router = APIRouter(prefix="/api/plugins", tags=["plugins"])
_HOST_ONLY = [host_access_only("Plugins"), Depends(require_trusted_request)]


class PluginEntry(BaseModel):
    name: str
    title: str
    description: str
    # Why `plugin.json` is unusable.
    error: str | None


class PluginList(BaseModel):
    # By project slug.
    projects: dict[str, list[PluginEntry]]


class PluginPage(BaseModel):
    kind: Literal["tsx", "html"]
    source: str


class ActionCall(BaseModel):
    input: dict[str, JsonValue] = {}


class ActionResult(BaseModel):
    result: JsonValue


def project_directory(
    slug: str, store: ProjectStore = Depends(get_project_store), roots: FileRoots = Depends(get_file_roots)
) -> Path | None:
    """The project's folder on disk (`project_folder`), None when it has none."""
    with http_errors((FileNotFoundError, 404, "Project not found")):
        linked_root = store.get_project(slug)["linked_root"]
    folder = project_folder(slug, linked_root, roots.roots())
    return Path(folder) if folder else None


ProjectDirectory = Annotated[Path | None, Depends(project_directory)]


@router.get("", response_model=PluginList, dependencies=_HOST_ONLY)
def list_plugins() -> PluginList:
    return PluginList(
        projects={
            project: [PluginEntry(name=p.name, title=p.title, description=p.description, error=p.error) for p in found]
            for project, found in plugins.all_plugins().items()
        }
    )


@router.get("/{slug}/{name}/page", response_model=PluginPage, dependencies=_HOST_ONLY)
def get_page(slug: str, name: str) -> PluginPage:
    with http_errors(*PLUGIN_ERRORS):
        page = plugins.read_page(plugins.get_plugin(slug, name))
    return PluginPage(kind=page.kind, source=page.source)


@router.post("/{slug}/{name}/actions/{action}", response_model=ActionResult, dependencies=_HOST_ONLY)
async def call_action(slug: str, name: str, action: str, body: ActionCall, directory: ProjectDirectory) -> ActionResult:
    with http_errors(*PLUGIN_ERRORS):
        plugin = await asyncio.to_thread(plugins.get_plugin, slug, name)
        return ActionResult(result=await plugin_service.host().call(plugin, directory, action, body.input))


@router.websocket("/{slug}/{name}/live")
async def live(
    websocket: WebSocket,
    slug: str,
    name: str,
    directory: ProjectDirectory,
    identity: RequestIdentity = Depends(get_request_identity),
) -> None:
    if not is_allowed_websocket(websocket, identity):
        await websocket.close(code=POLICY_VIOLATION)
        return
    try:
        plugin = await asyncio.to_thread(plugins.get_plugin, slug, name)
    except PluginNotFound:
        await websocket.close(code=POLICY_VIOLATION)
        return
    await websocket.accept()
    try:
        await report_page(websocket, plugin_service.host(), plugin, directory)
    except UpstreamUnavailable:  # the page connects again
        await websocket.close(code=status.WS_1012_SERVICE_RESTART)
