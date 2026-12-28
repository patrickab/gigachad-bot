"""Which host names the backend answers to, and which browser pages may send it requests and open its sockets.

Identity comes from the network, not a cookie, so any page the user opens carries the login. The middlewares guard every route;
a socket route has to check its origin itself.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.datastructures import Headers
from starlette.websockets import WebSocket

from config import APP_ORIGINS, CORS_ORIGINS
from lib.foundation.machine_settings import MachineFileError, MachineSettingsUnavailable, machine_settings

if TYPE_CHECKING:
    from starlette.requests import HTTPConnection
    from starlette.types import ASGIApp, Receive, Scope, Send

    from backend.identity import RequestIdentity

log = logging.getLogger(__name__)

POLICY_VIOLATION = 1008
CROSS_SITE_REFUSED = "Cross-site request refused"
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
# `Sec-Fetch-Site` of the backend's own pages and of an address the user typed
_OWN_SITES = frozenset({"same-origin", "none"})
# GET routes the app shows as an image, a frame or a link: from another site such a request names no `Origin`. They change
# nothing, and a foreign page that embeds one cannot read the answer
_EMBEDDED_PATHS = re.compile(
    r"/api/threads/(legacy/)?[^/]+/images/.+"
    r"|/api/threads/[^/]+/widgets/[^/]+/page"
    r"|/api/latex/templates/[^/]+/previews/.+\.png"
    r"|/api/repo-map/explorer/"
)


def _host_name(url: str) -> str | None:
    try:
        return urlsplit(url).hostname
    except ValueError:
        return None


def is_loopback_url(url: str) -> bool:
    """Whether *url* is an address of this machine by a loopback name, on any port."""
    return _host_name(url) in _LOOPBACK_HOSTS


def is_known_host(host: str | None, machine_host: str | None) -> bool:
    """Whether a `Host` header names loopback, a listed CORS origin or *machine_host*, on any port."""
    name = _host_name(f"//{host or ''}")
    if name is None:
        return False
    listed_names = {_host_name(origin) for origin in CORS_ORIGINS}
    return name in _LOOPBACK_HOSTS or name in listed_names or name == machine_host


def _read_machine_host() -> str | None:
    """This machine's Tailscale name, None without a tailnet or readable machine settings."""
    try:
        machine = machine_settings()
    except (MachineFileError, MachineSettingsUnavailable) as exc:
        log.warning("Requests to this machine's Tailscale name are refused until a restart, its settings cannot be read: %s", exc)
        return None
    return f"{machine.name}.{machine.tailnet}" if machine.tailnet else None


class KnownHostMiddleware:
    """Refuses every request and WebSocket under an unknown host name; a changed Tailscale name counts after a restart."""

    # A page whose name resolves to loopback (DNS rebinding) is same-origin and could forge Tailscale's identity headers

    def __init__(self, app: ASGIApp) -> None:
        self._app = app
        self._machine_host: str | None = None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            self._machine_host = await asyncio.to_thread(_read_machine_host)
            await self._app(scope, receive, send)
            return
        host = Headers(scope=scope).get("host")
        if is_known_host(host, self._machine_host):
            await self._app(scope, receive, send)
            return
        if scope["type"] == "websocket":
            await WebSocket(scope, receive, send).close(code=POLICY_VIOLATION)
            return
        reason = f"Unknown host {host}: to open the app under this name, list its address in GIGACHAD_CORS_ORIGINS and restart"
        refusal = JSONResponse({"detail": reason}, status_code=403)
        await refusal(scope, receive, send)


def is_trusted_origin(origin: str | None) -> bool:
    """Whether the origin is the app's own: a listed one, or a loopback one while the list is the `*` default."""
    if not origin:
        return False
    if origin in APP_ORIGINS:
        return True
    if "*" not in CORS_ORIGINS:
        return origin in CORS_ORIGINS
    return is_loopback_url(origin)


class ForeignOriginMiddleware:
    """Answers 403 to every HTTP request that names an untrusted `Origin`: CORS only keeps a page from reading the answer."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        origin = Headers(scope=scope).get("origin") if scope["type"] == "http" else None
        if origin is None or is_trusted_origin(origin):
            await self._app(scope, receive, send)
            return
        refusal = JSONResponse({"detail": CROSS_SITE_REFUSED}, status_code=403)
        await refusal(scope, receive, send)


def is_allowed_websocket(websocket: WebSocket, identity: RequestIdentity | None = None) -> bool:
    """Whether the socket's `Origin` is trusted and *identity*, when given, has host access."""
    return is_trusted_origin(websocket.headers.get("origin")) and (identity is None or identity.has_host_access)


def is_trusted_request(request: Request) -> bool:
    """Whether the app's own pages sent the request: a change without an `Origin` counts as foreign."""
    # Browsers name an `Origin` with every change, but not with a read such as a plain `<img src>`
    origin = request.headers.get("origin")
    if origin is not None:
        return is_trusted_origin(origin)
    return request.method in {"GET", "HEAD"} and _is_own_site(request)


def _is_own_site(connection: HTTPConnection) -> bool:
    # Only browsers send the header: without it a script or service asks
    return connection.headers.get("sec-fetch-site", "same-origin") in _OWN_SITES


def is_sent_by_another_site(connection: HTTPConnection) -> bool:
    """Whether another site's page sent the request without an `Origin`, other than to show an image, frame or link of the app."""
    # The origin check decides about a request that names one: the app's own pages may be on another site
    if "origin" in connection.headers:
        return False
    is_embeddable = connection.scope.get("method") in {"GET", "HEAD"} and _EMBEDDED_PATHS.fullmatch(connection.url.path)
    return not _is_own_site(connection) and not is_embeddable


def require_trusted_request(request: Request) -> None:
    """Route dependency that answers 403 to a request the app's own pages did not send."""
    if not is_trusted_request(request):
        raise HTTPException(status_code=403, detail=CROSS_SITE_REFUSED)
