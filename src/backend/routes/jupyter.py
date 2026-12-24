"""Jupyter notebooks for logins with host access (`backend.identity.HOST_CAPABILITY`), kernels run as the host user.

- `GET /api/jupyter/kernelspecs?path=<abs .ipynb>` → `{"default", "specs": [{"name", "display_name", "language", "needs_ipykernel"}]}`
- `POST /api/jupyter/kernel {"path", "name"}` → `{"kernel_id", "name"}`: the notebook's kernel, started in its folder
- `DELETE /api/jupyter/kernel?path=` → 204, shuts the notebook's kernel down
- `/api/jupyter/server/{path}` (HTTP and WebSocket): the Jupyter Server API (kernels, kernelspecs, sessions, events), the
  browser's own credentials are replaced by the server's token. Other upstream paths answer 404, and changes are limited to a
  kernel's restart, interrupt and end plus the sessions of kernels started above (kernels start only through `POST /kernel`).
  Kept out of the OpenAPI schema, so the frontend's generated API types leave it untyped.

Every HTTP route refuses requests that no page of the app sent (`backend.websocket_origin.require_trusted_request`): changes need
a trusted `Origin`, reads may not be cross-site.

These routes check the browser (host access, trusted origin, file roots) and hand the rest to the Jupyter service, the one process
all workers share (`lib.jupyter_service`). The file roots can run git per mounted clone, so they are only asked in a worker thread.
How the server runs, what the specs are and where kernels live is `lib.jupyter`.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, WebSocket
from pydantic import BaseModel
from starlette import status

from backend.identity import RequestIdentity, get_request_identity, host_access_only
from backend.reverse_proxy import PROXIED_METHODS, has_body, relay_websocket, streaming_response
from backend.routes.deps import get_file_roots
from backend.websocket_origin import POLICY_VIOLATION, is_allowed_websocket, require_trusted_request
from lib import jupyter, jupyter_service
from lib.file_roots import FileRoots
from lib.jupyter import KernelRef, KernelSpecList
from lib.jupyter_service import RemoteJupyterHost
from lib.upstream import UpstreamUnavailable

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

log = logging.getLogger(__name__)

router = APIRouter(prefix="/api/jupyter", tags=["jupyter"])
_host_only = host_access_only("Jupyter")
_trusted = Depends(require_trusted_request)

_MAX_SESSION_BODY = 64 * 1024


class StartKernelRequest(BaseModel):
    path: str
    name: str


def get_jupyter_host() -> RemoteJupyterHost:
    return jupyter_service.host()  # type: ignore[return-value]  # tests put an in-process JupyterHost in its place


def _allowed_notebook(roots: FileRoots, path: str) -> str:
    """The resolved path of the notebook *path* when the file roots reach it, else a 404 like any other path outside them."""
    notebook = jupyter.notebook_path(path)
    if not roots.contains(notebook):
        raise HTTPException(status_code=404, detail=f"Path outside file roots: {path}")
    return str(notebook)


def _working_directory(roots: FileRoots, notebook: str) -> str:
    """Where the notebook's kernel runs: the mounted root holding it, so repo-relative paths resolve, else its folder."""
    with contextlib.suppress(ValueError):
        return str(roots.root_of(notebook))
    return str(Path(notebook).parent)


@router.get("/kernelspecs", response_model=KernelSpecList, dependencies=[_host_only, _trusted])
async def list_kernelspecs(
    path: str = Query(...), host: RemoteJupyterHost = Depends(get_jupyter_host), roots: FileRoots = Depends(get_file_roots)
) -> KernelSpecList:
    notebook = await asyncio.to_thread(_allowed_notebook, roots, path)
    return await asyncio.to_thread(host.kernelspecs, notebook)


@router.post("/kernel", response_model=KernelRef, dependencies=[_host_only, _trusted])
async def start_kernel(
    req: StartKernelRequest, host: RemoteJupyterHost = Depends(get_jupyter_host), roots: FileRoots = Depends(get_file_roots)
) -> KernelRef:
    notebook = await asyncio.to_thread(_allowed_notebook, roots, req.path)
    working_directory = await asyncio.to_thread(_working_directory, roots, notebook)
    return await asyncio.to_thread(host.start_kernel, notebook, req.name, working_directory)


@router.delete("/kernel", status_code=204, dependencies=[_host_only, _trusted])
async def shutdown_kernel(
    path: str = Query(...), host: RemoteJupyterHost = Depends(get_jupyter_host), roots: FileRoots = Depends(get_file_roots)
) -> Response:
    notebook = await asyncio.to_thread(_allowed_notebook, roots, path)
    await asyncio.to_thread(host.shutdown_kernel, notebook)
    return Response(status_code=204)


def _denied(path: str) -> HTTPException:
    log.debug("Jupyter proxy denied %s", path)
    return HTTPException(status_code=404, detail="Not found")


async def _session_body(request: Request) -> bytes:
    """The whole body of a session request, which is read to be checked before it is forwarded."""
    body = b""
    async for chunk in request.stream():
        body += chunk
        if len(body) > _MAX_SESSION_BODY:
            raise HTTPException(status_code=413, detail="Session request too large")
    return body


async def _replay(body: bytes) -> AsyncIterator[bytes]:
    yield body


# Out of the OpenAPI schema: an untyped pass-through whose methods would share one operation id.
@router.api_route(
    "/server/{path:path}", methods=PROXIED_METHODS, dependencies=[_host_only, _trusted], include_in_schema=False
)
async def proxy_http(path: str, request: Request, host: RemoteJupyterHost = Depends(get_jupyter_host)) -> Response:
    if not jupyter.is_proxied_path(path):
        raise _denied(path)
    if not jupyter.allows_method(request.method, path):
        log.debug("Jupyter proxy denied %s %s", request.method, path)
        raise HTTPException(status_code=405, detail="Method not allowed")
    body = request.stream() if has_body(request) else None
    if request.method in {"POST", "PATCH"} and path.startswith("api/sessions"):
        content = await _session_body(request)
        await asyncio.to_thread(host.check_session, request.method, content)
        body = _replay(content)
    upstream = await host.open_http(request.method, path, request.query_params.multi_items(), request.headers.items(), body)
    return streaming_response(upstream, jupyter.drops_response_header)


@router.websocket("/server/{path:path}")
async def proxy_websocket(
    websocket: WebSocket,
    path: str,
    identity: RequestIdentity = Depends(get_request_identity),
    host: RemoteJupyterHost = Depends(get_jupyter_host),
) -> None:
    if not is_allowed_websocket(websocket, identity):
        await websocket.close(code=POLICY_VIOLATION)
        return
    if not jupyter.is_proxied_path(path):
        log.debug("Jupyter proxy denied %s", path)
        await websocket.close(code=POLICY_VIOLATION)
        return
    try:
        upstream = await host.open_websocket(path, websocket.query_params.multi_items(), websocket.scope.get("subprotocols", []))
    except UpstreamUnavailable as exc:
        log.warning("%s", exc)
        await websocket.close(code=status.WS_1013_TRY_AGAIN_LATER)
        return
    await relay_websocket(websocket, upstream)
