"""The backend workers' way to the one `lib.host_programs.plugins.PluginHost`, which `backend.plugin_service` runs.

- Every worker shares its servers and open pages over the Unix socket `GIGACHAD_PLUGINS_SOCKET`: a change one worker's call
  makes reaches the page another worker serves, and a plugin has one process
- `RemotePluginHost` has the methods of `PluginHost` the routes call and raises the same exceptions, `UpstreamUnavailable`
  when the service does not answer
- Without the variable the host runs in this process, right only for a backend with a single worker (previews, tests).
  `run-backend.sh` always sets it
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from typing import TYPE_CHECKING, Any
from urllib.parse import urlencode

import httpx

from lib.foundation.upstream import UpstreamRequestFailed, UpstreamUnavailable, error_message, unreachable
from lib.host_programs import plugins
from lib.host_programs.plugins import PluginFailed, PluginNotFound

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from lib.host_programs.plugins import Listener, Plugin, PluginHost

SOCKET_VARIABLE = "GIGACHAD_PLUGINS_SOCKET"
_LABEL = "Plugin service"
_CONNECT_SECONDS = 10.0


class RemotePluginHost:
    """`PluginHost` in the plugin service. Lives on the event loop."""

    def __init__(self, socket: str) -> None:
        self._socket = socket
        # An action may take as long as it needs, and any number may run at once
        self._client = httpx.AsyncClient(
            transport=httpx.AsyncHTTPTransport(uds=socket, limits=httpx.Limits(max_connections=None)),
            base_url="http://plugin-service",
            timeout=httpx.Timeout(None, connect=_CONNECT_SECONDS),
        )

    async def actions(self, plugin: Plugin, project: Path | None) -> list[dict[str, Any]]:
        return await self._post("/actions", plugin, project)

    async def call(self, plugin: Plugin, project: Path | None, action: str, arguments: dict[str, Any]) -> object:
        return await self._post("/call", plugin, project, action=action, input=arguments)

    @contextlib.asynccontextmanager
    async def page(self, plugin: Plugin, project: Path | None, listener: Listener) -> AsyncIterator[asyncio.Future[None]]:
        """As `PluginHost.page`; the future is done once the service is gone."""
        from websockets.asyncio.client import unix_connect
        from websockets.exceptions import WebSocketException

        query = urlencode(_target(plugin, project))
        try:
            socket = await unix_connect(self._socket, f"ws://plugin-service/live?{query}", compression=None)
        except (OSError, WebSocketException, TimeoutError) as error:
            raise UpstreamUnavailable(f"{_LABEL} refused the connection: {error}") from error

        async def forward() -> None:
            with contextlib.suppress(WebSocketException):
                async for message in socket:
                    await listener(json.loads(message)["type"])

        async with socket:
            forwarding = asyncio.create_task(forward())
            try:
                yield forwarding
            finally:
                forwarding.cancel()
                await asyncio.gather(forwarding, return_exceptions=True)

    async def close(self) -> None:
        """Close this worker's connections; the service keeps the plugins running."""
        await self._client.aclose()

    async def _post(self, path: str, plugin: Plugin, project: Path | None, **body: object) -> Any:  # noqa: ANN401 - an action's JSON
        with unreachable(_LABEL):
            response = await self._client.post(path, json={**_target(plugin, project), **body})
        if response.status_code == 404:
            raise PluginNotFound(error_message(response))
        if response.status_code == 422:
            raise PluginFailed(error_message(response))
        if response.is_error:
            raise UpstreamRequestFailed(response.status_code, error_message(response))
        return response.json()


def _target(plugin: Plugin, project: Path | None) -> dict[str, str]:
    return {"slug": plugin.project, "name": plugin.name, **({"directory": str(project)} if project else {})}


_remote: RemotePluginHost | None = None


def host() -> RemotePluginHost | PluginHost:
    """The host this worker's routes use. Call on the event loop."""
    global _remote
    if socket := os.environ.get(SOCKET_VARIABLE):
        _remote = _remote or RemotePluginHost(socket)
        return _remote
    return plugins.host


async def aclose() -> None:
    """For the end of the worker: close its connections, or its own host with the plugins it runs."""
    global _remote
    current, _remote = _remote or plugins.host, None
    await current.close()
