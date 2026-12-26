"""The plugin service: the one process that runs the servers of the project plugins (`lib.host_programs.plugins.PluginHost`).

- Every backend worker reaches it through `lib.host_programs.plugin_service` over a Unix socket (`GIGACHAD_PLUGINS_SOCKET`). Workers
  check the browser (host access, trusted origin) or genai-host's token, this service trusts its socket: it lives in a folder only
  the host user can enter
- `run-backend.sh` starts it before the workers. The plugins end with it, a backend reload or worker restart keeps them
- An unknown plugin answers 404, the plugin's own failure 422. `WS /live` stays open while a page is and reports its events

Run: `uvicorn backend.plugin_service:app --app-dir src --uds "$GIGACHAD_PLUGINS_SOCKET"`
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, WebSocket
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette import status
from starlette.websockets import WebSocketState

from backend.http_plumbing import http_errors
from lib.foundation.process_owner import reap_orphans, stop_owned
from lib.host_programs import plugins
from lib.host_programs.plugins import Plugin, PluginFailed, PluginHost, PluginNotFound

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from lib.host_programs.plugin_service import RemotePluginHost

log = logging.getLogger(__name__)

PLUGIN_ERRORS = ((PluginNotFound, 404, None), (PluginFailed, 422, None))


class Target(BaseModel):
    slug: str
    name: str
    directory: Path | None = None


class Call(Target):
    action: str
    input: dict[str, Any]


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    if reaped := reap_orphans():  # servers a killed service left behind
        log.warning("Stopped %d processes an earlier service left running: %s", len(reaped), reaped)
    yield
    await plugins.host.close()
    stop_owned()


app = FastAPI(title="gigachad-bot plugins", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


async def _plugin(target: Target) -> Plugin:
    return await asyncio.to_thread(plugins.get_plugin, target.slug, target.name)


# Results are plain JSON already: `JSONResponse` skips FastAPI's walk through large tables.
@app.post("/actions")
async def actions(target: Target) -> JSONResponse:
    with http_errors(*PLUGIN_ERRORS):
        return JSONResponse(await plugins.host.actions(await _plugin(target), target.directory))


@app.post("/call")
async def call(request: Call) -> JSONResponse:
    with http_errors(*PLUGIN_ERRORS):
        return JSONResponse(await plugins.host.call(await _plugin(request), request.directory, request.action, request.input))


@app.websocket("/live")
async def live(websocket: WebSocket, slug: str, name: str, directory: Path | None = None) -> None:
    try:
        plugin = await _plugin(Target(slug=slug, name=name))
    except PluginNotFound:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return
    await websocket.accept()
    await report_page(websocket, plugins.host, plugin, directory)


async def report_page(websocket: WebSocket, host: PluginHost | RemotePluginHost, plugin: Plugin, project: Path | None) -> None:
    """Report the plugin's events on the accepted *websocket* until its client leaves or *host* is gone."""

    async def report(event: str) -> None:
        await websocket.send_json({"type": event})

    async def client_left() -> None:
        while (await websocket.receive())["type"] != "websocket.disconnect":
            pass

    async with host.page(plugin, project, report) as host_gone:
        leaving = asyncio.create_task(client_left())
        try:
            await asyncio.wait({leaving, host_gone}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            leaving.cancel()
            await asyncio.gather(leaving, return_exceptions=True)
    if websocket.client_state is WebSocketState.CONNECTED:
        await websocket.close(code=status.WS_1012_SERVICE_RESTART)
