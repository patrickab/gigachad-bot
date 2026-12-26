"""Which host names the backend answers to and which browser pages may reach it: HTTP requests and WebSocket upgrades.

- `KnownHostMiddleware` guards the backend app (`backend.server`) and the preview gate (`backend.preview_gate`): a page whose name
  resolves to loopback (DNS rebinding) counts as same-origin and can forge the identity headers Tailscale Serve sets, so no
  request with an unknown `Host` gets as far as those headers. `is_known_host` is the rule
- `lib.foundation.machine_settings` gives this machine's Tailscale name, read once at start: a changed machine file needs a restart
- `ForeignOriginMiddleware` guards the whole app (`backend.server`): no HTTP request with an untrusted `Origin` reaches a route
- WebSockets pass it unchecked: each socket route asks `is_allowed_websocket` itself
- Without an `Origin`, host routes also look at `Sec-Fetch-Site` (`is_sent_by_another_site`, used by
  `backend.identity.host_access_only`). `require_trusted_request` is stricter: it also refuses a change without an `Origin`, which
  only scripts and services send
- `is_loopback_url` is the one test for loopback names. `backend.identity` gives the development login to such a `Host` only, a
  known host is not enough
- The app often runs on another site than the backend (localhost page, desktop app, Vercel), so its pages reach it cross-site.
  A `fetch` then names a trusted `Origin`; an image, a frame or a link names none and has to be in `_EMBEDDED_PATHS`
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

from config import CORS_ORIGINS, DESKTOP_APP_ORIGIN
from lib.foundation.machine_settings import MachineFileError, MachineSettingsUnavailable, machine_settings

if TYPE_CHECKING:
    from starlette.requests import HTTPConnection
    from starlette.types import ASGIApp, Receive, Scope, Send

    from backend.identity import RequestIdentity

log = logging.getLogger(__name__)

# Close code of a refused upgrade: the host, the origin or the login may not open the socket.
POLICY_VIOLATION = 1008
CROSS_SITE_REFUSED = "Cross-site request refused"
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
# `Sec-Fetch-Site` of the backend's own pages and of an address the user typed.
_OWN_SITES = frozenset({"same-origin", "none"})
# Host GET routes the app shows as an image, a frame or a link. They change nothing, and a page of another site that embeds one
# cannot read the answer.
_EMBEDDED_PATHS = re.compile(
    r"/api/threads/(legacy/)?[^/]+/images/.+"
    r"|/api/threads/[^/]+/widgets/[^/]+/page"
    r"|/api/latex/templates/[^/]+/previews/.+\.png"
    r"|/api/repo-map/explorer/"
)


def _host_name(url: str) -> str | None:
    """The lower-case host name of *url*, None when it has none or is malformed."""
    try:
        return urlsplit(url).hostname
    except ValueError:
        return None


def is_loopback_url(url: str) -> bool:
    """Whether *url* names this machine by a loopback name, on any port; a malformed one does not."""
    return _host_name(url) in _LOOPBACK_HOSTS


def is_known_host(host: str | None, machine_host: str | None) -> bool:
    """Whether a `Host` header names loopback, an address listed in `GIGACHAD_CORS_ORIGINS` or *machine_host*, on any port."""
    name = _host_name(f"//{host or ''}")
    if name is None:
        return False
    listed_names = {_host_name(origin) for origin in CORS_ORIGINS}
    return name in _LOOPBACK_HOSTS or name in listed_names or name == machine_host


def _read_machine_host() -> str | None:
    """This machine's Tailscale name, None without a tailnet or, with the reason logged, when its settings cannot be read. Blocks."""
    try:
        machine = machine_settings()
    except (MachineFileError, MachineSettingsUnavailable) as exc:
        log.warning("Requests to this machine's Tailscale name are refused until a restart, its settings cannot be read: %s", exc)
        return None
    return f"{machine.name}.{machine.tailnet}" if machine.tailnet else None


class KnownHostMiddleware:
    """Refuse every HTTP request (403) and WebSocket whose `Host` is not known, before anything reads its headers.

    Learns this machine's Tailscale name when the server starts the app: the name is unknown while no lifespan ran.
    """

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
    """Allow-listed origins, or loopback ones while CORS is the `*` default.

    CORS does not cover WebSockets, and a terminal is code execution on this host,
    so any page a user visits must not be able to open one.
    """
    if not origin:
        return False
    if origin == DESKTOP_APP_ORIGIN:
        return True
    if "*" not in CORS_ORIGINS:
        return origin in CORS_ORIGINS
    return is_loopback_url(origin)


class ForeignOriginMiddleware:
    """Answer 403 to every HTTP request whose `Origin` is present and not trusted, before it reaches a route."""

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
    """Whether *websocket* may be accepted: its `Origin` is trusted and, when given, the *identity* holds host access."""
    return is_trusted_origin(websocket.headers.get("origin")) and (identity is None or identity.has_host_access)


def is_trusted_request(request: Request) -> bool:
    """Whether *request* comes from the app's own pages: a trusted `Origin`, or for a read without one a request no other site sent."""
    # Identity comes from the tailnet, not a cookie, so any page the user opens carries their login. CORS stops such a page from
    # reading the answer, not from sending it: a change needs a trusted `Origin` (browsers send one on every POST, PATCH and
    # DELETE), a read without `Origin` (a plain `<img src>`) must not be flagged cross-site by `Sec-Fetch-Site`.
    origin = request.headers.get("origin")
    if origin is not None:
        return is_trusted_origin(origin)
    return request.method in {"GET", "HEAD"} and _is_own_site(request)


def _is_own_site(connection: HTTPConnection) -> bool:
    """Whether `Sec-Fetch-Site` names no other site; only browsers send it, so a request without it counts as own."""
    return connection.headers.get("sec-fetch-site", "same-origin") in _OWN_SITES


def is_sent_by_another_site(connection: HTTPConnection) -> bool:
    """Whether `Sec-Fetch-Site` names another site on a request without `Origin`.

    - With an `Origin`, `ForeignOriginMiddleware` or the socket's own check decides: the app's pages may be on another site
    - Without either header it comes from a script or service
    """
    if "origin" in connection.headers:
        return False
    is_embeddable = connection.scope.get("method") in {"GET", "HEAD"} and _EMBEDDED_PATHS.fullmatch(connection.url.path)
    return not _is_own_site(connection) and not is_embeddable


def require_trusted_request(request: Request) -> None:
    """Dependency answering 403 to a request that is not `is_trusted_request`."""
    if not is_trusted_request(request):
        raise HTTPException(status_code=403, detail=CROSS_SITE_REFUSED)
