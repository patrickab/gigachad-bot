"""Identity gate in front of every factory preview: one port for all of them, picked by the URL path.

- Consumes the factory previews on loopback ports `lib.foundation.addresses.PREVIEW_PORTS`, provides them to the browser
  at `lib.previews.preview_runtime.preview_gate_url()` (Tailscale Serve terminates HTTPS in production)
- `/preview/<port>/...` reaches the preview's frontend with the path kept, which Next serves under that base path.
  `/preview-api/<port>/...` reaches its backend with the prefix stripped
- A preview runs the task agent's code as the host user: only the local dev login
  (`backend.identity.request_login`) and Tailnet logins granted `HOST_CAPABILITY` pass, everyone else gets 403
- Only host names the app knows are answered (`backend.websocket_origin.KnownHostMiddleware`): Serve strips forged identity
  headers, a request sent straight to the loopback port keeps them
- The login comes from the network, not a cookie, so any page the user opens carries it: only the gate's own pages may
  send requests or open sockets, other sites (the app's preview tab included) may only navigate here
- `COPY_PATH` is the gate's own page, which lets the app open a preview as a copy of the agent's browser: framed by the app, it takes
  the agent page's address and `sessionStorage` from a message, stores them in this origin and goes to that address. It listens
  only to the app's origins, so no other site can plant state in a preview
- An origin of its own, so preview code never shares one with the real backend API
- The upstream sees its own loopback `Host` and `Origin` (Next's dev server and the backend's WebSocket routes refuse
  others) and no Tailnet identity headers. Streams both ways, WebSockets included (hot reload, terminals)

Run: `uvicorn backend.preview_gate:app --app-dir src --host 127.0.0.1 --port 30185`
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import json
import re
from urllib.parse import urlsplit

import httpx
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import HTTPConnection, Request
from starlette.responses import HTMLResponse, PlainTextResponse, Response
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidHandshake

from backend.identity import CAPABILITIES_HEADER, has_host_access, host_denied, request_login
from backend.reverse_proxy import LOGIN_HEADER, METHODS, relay_websocket, streaming_response
from backend.websocket_origin import KnownHostMiddleware
from config import APP_ORIGINS, CORS_ORIGINS
from lib.foundation.addresses import PREVIEW_PORTS
from lib.foundation.upstream import forwardable_headers

# `preview` keeps the whole path for the upstream, `preview-api` strips its prefix.
_ROUTE = re.compile(rb"^/(preview|preview-api)/(\d{1,5})(/.*)?$")
_REPLACED_HEADERS = frozenset({"content-length", "host", "origin", LOGIN_HEADER, CAPABILITIES_HEADER.lower()})
# Handshake fields the WebSocket client writes itself.
_WEBSOCKET_HANDSHAKE_HEADERS = frozenset(
    {"sec-websocket-key", "sec-websocket-version", "sec-websocket-extensions", "sec-websocket-protocol"}
)
_POLICY_VIOLATION = 1008
_UPSTREAM_ERROR = 1011

COPY_PATH = "/preview-copy"
# The app's origin: a listed one, one on this gate's host name (production's own address is not in the gate's list), or any
# loopback one while the list is the `*` default, as `websocket_origin.is_trusted_origin` has it.
_COPY_PAGE = """<!doctype html>
<meta charset="utf-8">
<title>Opening the page</title>
<script>
const trustedOrigins = __TRUSTED_ORIGINS__
const isLoopbackTrusted = trustedOrigins.includes("*")
function isApp(origin) {
  if (trustedOrigins.includes(origin)) return true
  if (!URL.canParse(origin)) return false
  const { hostname } = new URL(origin)
  return hostname === location.hostname || (isLoopbackTrusted && ["localhost", "127.0.0.1", "[::1]"].includes(hostname))
}
addEventListener("message", ({ source, origin, data }) => {
  if (source !== parent || !isApp(origin) || data?.type !== "gigachad.preview-copy" || !URL.canParse(data.url)) return
  const page = new URL(data.url)
  if (page.origin !== location.origin || !page.pathname.startsWith("/preview/")) return
  // Previews share this storage and mark their keys `<name>@<preview id>` (`sessionKey`): those of other previews stay
  const previewOf = (key) => key.split("@")[1]
  const copied = new Set(Object.keys(data.session).map(previewOf))
  for (const key of Object.keys(sessionStorage)) {
    if (!previewOf(key) || copied.has(previewOf(key))) sessionStorage.removeItem(key)
  }
  for (const [key, value] of Object.entries(data.session)) sessionStorage.setItem(key, value)
  location.replace(page.href)
})
parent.postMessage({ type: "gigachad.preview-copy-ready" }, "*")
</script>
"""

# Tests swap in an `httpx.MockTransport`, None is the real network.
_transport: httpx.AsyncBaseTransport | None = None


def is_allowed(connection: HTTPConnection) -> bool:
    """Whether the request comes from the local dev login or a Tailnet login holding the host capability."""
    login = request_login(connection.headers.get(LOGIN_HEADER), connection.headers.get("host"))
    return bool(login) and has_host_access(login, connection.headers.get(CAPABILITIES_HEADER))


def is_same_origin(connection: HTTPConnection) -> bool:
    """Whether the `Origin` a browser sent is the gate's own, the address the request itself went to."""
    host = connection.headers.get("host", "").lower()
    return bool(host) and urlsplit(connection.headers.get("origin", "")).netloc.lower() == host


def is_trusted_request(request: Request) -> bool:
    """Whether no other site sent *request*, except as a plain navigation (a link, the app's preview frame)."""
    if "origin" in request.headers:
        return is_same_origin(request)
    if request.headers.get("sec-fetch-site", "none") in {"same-origin", "none"}:
        return True
    return request.method in {"GET", "HEAD"} and request.headers.get("sec-fetch-mode") == "navigate"


def upstream_target(connection: HTTPConnection) -> tuple[str, str] | None:
    """Loopback authority (`127.0.0.1:<port>`) and request target of the preview a path names, None for any other path.

    Examples
    --------
    `/preview/8101/_next/x.js?v=1` -> `("127.0.0.1:8101", "/preview/8101/_next/x.js?v=1")`
    `/preview-api/8100/api/config` -> `("127.0.0.1:8100", "/api/config")`
    """
    raw_path = connection.scope.get("raw_path") or connection.url.path.encode()
    match = _ROUTE.match(raw_path)
    if match is None or int(match[2]) not in PREVIEW_PORTS:
        return None
    path = raw_path if match[1] == b"preview" else match[3] or b"/"
    query = connection.scope.get("query_string", b"")
    return f"127.0.0.1:{int(match[2])}", (path + (b"?" + query if query else b"")).decode("latin-1")


def _upstream_headers(connection: HTTPConnection, authority: str, dropped: frozenset[str] = frozenset()) -> list[tuple[str, str]]:
    """The browser's headers with `Host` and `Origin` set to the upstream's own."""
    headers = [*forwardable_headers(connection.headers.items(), _REPLACED_HEADERS | dropped), ("host", authority)]
    if "origin" in connection.headers:
        headers.append(("origin", f"http://{authority}"))
    return headers


async def copy_page(request: Request) -> Response:
    """The page that turns a preview's frame into a copy of the agent's browser (`COPY_PATH`)."""
    if not is_allowed(request):
        return PlainTextResponse(f"{host_denied('Factory previews')}\n", status_code=403)
    if not is_trusted_request(request):
        return PlainTextResponse("Cross-site request refused\n", status_code=403)
    # `<` escaped: a listed origin must not be able to end the script
    origins = json.dumps([*APP_ORIGINS, *CORS_ORIGINS]).replace("<", "\\u003c")
    return HTMLResponse(_COPY_PAGE.replace("__TRUSTED_ORIGINS__", origins), headers={"cache-control": "no-store"})


async def proxy(request: Request) -> Response:
    if not is_allowed(request):
        return PlainTextResponse(f"{host_denied('Factory previews')}\n", status_code=403)
    if not is_trusted_request(request):
        return PlainTextResponse("Cross-site request refused\n", status_code=403)
    target = upstream_target(request)
    if target is None:
        return PlainTextResponse("No preview at this path\n", status_code=404)
    authority, path = target
    client: httpx.AsyncClient = request.app.state.client
    upstream_request = client.build_request(
        request.method, f"http://{authority}{path}", headers=_upstream_headers(request, authority), content=request.stream()
    )
    try:
        upstream = await client.send(upstream_request, stream=True)
    except httpx.HTTPError as exc:
        return PlainTextResponse(f"The preview does not answer: {exc}\n", status_code=502)
    return streaming_response(upstream)


async def proxy_websocket(websocket: WebSocket) -> None:
    target = upstream_target(websocket)
    # CORS does not cover sockets, and a preview's terminal is code execution on this host.
    if not is_allowed(websocket) or not is_same_origin(websocket) or target is None:
        await websocket.close(code=_POLICY_VIOLATION)
        return
    authority, path = target
    try:
        upstream = await connect(
            f"ws://{authority}{path}",
            additional_headers=_upstream_headers(websocket, authority, _WEBSOCKET_HANDSHAKE_HEADERS),
            subprotocols=websocket.scope["subprotocols"] or None,
            max_size=None,
        )
    except (OSError, InvalidHandshake):
        await websocket.close(code=_UPSTREAM_ERROR)
        return
    await relay_websocket(websocket, upstream)


@asynccontextmanager
async def lifespan(app: Starlette) -> AsyncIterator[None]:
    # No read timeout: a preview streams chat answers and compiles pages on first request.
    async with httpx.AsyncClient(timeout=httpx.Timeout(10.0, read=None), transport=_transport) as client:
        app.state.client = client
        yield


app = Starlette(
    routes=[
        Route(COPY_PATH, copy_page),
        Route("/{path:path}", proxy, methods=METHODS),
        WebSocketRoute("/{path:path}", proxy_websocket),
    ],
    middleware=[Middleware(KnownHostMiddleware)],
    lifespan=lifespan,
)
