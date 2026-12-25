"""Which browser pages may reach the host (terminals, agent threads, Jupyter kernels, redeploys): WebSocket upgrades and HTTP requests.

- `is_sent_by_another_site` guards every host route (`backend.identity.host_access_only`), `require_trusted_request` is stricter:
  it also refuses a change without an `Origin`, which only scripts and services send
- The app often runs on another site than the backend (localhost page, desktop app, Vercel), so its pages reach it cross-site.
  A `fetch` then names a trusted `Origin`; an image, a frame or a link names none and has to be in `_EMBEDDED_PATHS`
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from fastapi import HTTPException, Request

from config import CORS_ORIGINS, DESKTOP_APP_ORIGIN

if TYPE_CHECKING:
    from fastapi import WebSocket
    from starlette.requests import HTTPConnection

    from backend.identity import RequestIdentity

# Close code of a refused upgrade: the origin or the login may not open the socket.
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
    return urlsplit(origin).hostname in _LOOPBACK_HOSTS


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
    """Whether a page outside the app sent the request; one without browser headers comes from a script or service and is not."""
    origin = connection.headers.get("origin")
    if origin is not None:
        return not is_trusted_origin(origin)
    is_embeddable = connection.scope.get("method") in {"GET", "HEAD"} and _EMBEDDED_PATHS.fullmatch(connection.url.path)
    return not _is_own_site(connection) and not is_embeddable


def require_trusted_request(request: Request) -> None:
    """Dependency answering 403 to a request that is not `is_trusted_request`."""
    if not is_trusted_request(request):
        raise HTTPException(status_code=403, detail=CROSS_SITE_REFUSED)
