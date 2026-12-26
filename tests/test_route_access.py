"""Who may call which route: a walk over every route and socket the backend registers, so a new one without its check fails.

- Requests go to the real app without its lifespan. Only the login's database lookup is faked
- They run in one event loop: a `TestClient` starts a thread and a loop per request, which took most of the walks' time
- `effects` stands in for the database pool, network connections and child processes: a refusal leaves it empty
"""

import asyncio
from collections.abc import AsyncIterator, Callable, Iterator
import importlib
import re
import socket
import subprocess
import sys
from typing import Any
from uuid import uuid4

from fastapi.dependencies.models import Dependant
from fastapi.routing import RouteContext, iter_route_contexts
import httpx
from ptyprocess import PtyProcess
import pytest

from backend import identity
from backend.identity import CAPABILITIES_HEADER, HOST_CAPABILITY, get_request_identity, host_access_only
from backend.routes import neovim, plugins
from backend.routes.deps import get_file_roots
from backend.routes.share_links import get_grant
from backend.routes.tool_server import require_genai_host_token
from backend.server import app
from backend.websocket_origin import CROSS_SITE_REFUSED, POLICY_VIOLATION
from lib.storage import postgres_pool
from tests.support.file_roots import mounted_roots
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

OPEN_ROUTES = {
    "/healthz": "the start scripts ask it whether the backend serves, it tells nothing else",
    "/api/theme.css": "share pages load it for guests without a login, it holds colours only",
    "/openapi.json": "FastAPI's description of the API, no data",
    "/docs": "FastAPI's page over that description",
    "/docs/oauth2-redirect": "belongs to that page",
    "/redoc": "FastAPI's second page over that description",
}
# Everything below these addresses runs code on the host or shows its agents: a login alone is not enough.
HOST_AREAS = (
    "/api/decisions", "/api/deploy", "/api/factory", "/api/jupyter", "/api/latex", "/api/machines", "/api/pi", "/api/plugins",
    "/api/repo-map", "/api/threads", "/api/workbench", "/api/fileroots/browse", "/api/fileroots/clone",
)
LOGIN_SOCKETS = {
    "/api/canvases/ws": "follows the login's own canvases, which run nothing on the host",
    "/api/files/watch": "reports changes of files the login may read, also in the mounts of one without host access",
}
# Host routes the app shows as an image, a frame or a link, which carry no `Origin` from the desktop app or a localhost page.
EMBEDDED_ROUTES = {
    "/api/threads/legacy/{session_id}/images/{entry_id}/{image_index}": "image of an old session",
    "/api/threads/{thread_id}/images/{image_id:path}": "image of a thread",
    "/api/threads/{thread_id}/widgets/{widget_id}/page": "a widget as a browser tab of its own",
    "/api/latex/templates/{theme}/previews/{group}/{name}.png": "preview image of a slide",
}

GUEST = {"Tailscale-User-Login": "guest@example.test"}
UNAPPROVED = {"Tailscale-User-Login": "mallory@example.test"}
HOST = {"Tailscale-User-Login": "owner@example.test", CAPABILITIES_HEADER: f'{{"{HOST_CAPABILITY}": [{{}}]}}'}
APP_PAGE = {"Origin": "http://localhost:2999"}
FOREIGN_PAGE = {"Origin": "https://evil.example"}
FOREIGN_EMBED = {"Sec-Fetch-Site": "cross-site"}


def _dependencies(dependant: Dependant) -> Iterator[Callable[..., Any] | None]:
    for dependency in dependant.dependencies:
        yield dependency.call
        yield from _dependencies(dependency)


def _demanded_right(route: RouteContext) -> str | None:
    """What *route* demands before its handler runs, the strongest first."""
    dependant = getattr(route, "dependant", None)
    demanded = set(_dependencies(dependant)) if dependant else set()
    host_check = host_access_only("any feature").dependency.__qualname__
    if any(getattr(call, "__qualname__", None) == host_check for call in demanded):
        return "host"
    rights = {require_genai_host_token: "token", get_grant: "share", get_request_identity: "login"}
    return next((right for call, right in rights.items() if call in demanded), None)


ROUTES = list(iter_route_contexts(app.routes))
HTTP_ROUTES = [route for route in ROUTES if route.methods]
SOCKET_PATHS = [route.path for route in ROUTES if not route.methods]
HOST_SOCKET_PATHS = [path for path in SOCKET_PATHS if path not in LOGIN_SOCKETS]
# An address the Jupyter proxy lets through: it refuses any other one with the code of a refused login.
JUPYTER_SOCKET = "/api/jupyter/server/api/kernels/3f6c0f0e-8a43-4d0b-9d6f-0d7a3c1f4a55/channels"
SOCKET_TIMEOUT_SECONDS = 5


def _address(path: str) -> str:
    """The route's path with every parameter filled in."""
    return re.sub(r"\{[^}]+\}", "1", path)


def _requests(right: str) -> list[tuple[str, str]]:
    """Method and path of every HTTP route that demands *right*."""
    return [(method, route.path) for route in HTTP_ROUTES if _demanded_right(route) == right for method in sorted(route.methods)]


@pytest.fixture
def effects(monkeypatch) -> list[str]:
    """What reached the database, the network or a child process; each such call also fails."""
    reached: list[str] = []

    def recorder(boundary: str) -> Callable[..., None]:
        def record(*_args: object, **_kwargs: object) -> None:
            reached.append(boundary)
            raise AssertionError(f"reached the {boundary}")

        return record

    class RecordingPool:
        def __getattr__(self, name: str) -> None:
            recorder(f"database: {name}")()

    monkeypatch.setattr(postgres_pool, "_postgres_pool", RecordingPool())
    monkeypatch.setattr(socket.socket, "connect", recorder("network"))
    monkeypatch.setattr(subprocess.Popen, "__init__", recorder("process"))
    monkeypatch.setattr(PtyProcess, "spawn", recorder("terminal"))
    return reached


@pytest.fixture
async def client(monkeypatch, tmp_path, effects) -> AsyncIterator[httpx.AsyncClient]:
    monkeypatch.setattr(identity, "resolve_user", lambda *_args: uuid4())
    monkeypatch.setenv("GIGACHAD_ALLOWED_LOGINS", GUEST["Tailscale-User-Login"])
    # Without a token file genai-host's routes refuse everybody, whatever they compare
    token_file = tmp_path / "genai-host.token"
    token_file.write_text("genai-host-full-token")
    monkeypatch.setenv("GENAI_HOST_TOKEN_FILE", str(token_file))
    transport = httpx.ASGITransport(app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
        yield client


async def _answers(
    client: httpx.AsyncClient, requests: list[tuple[str, str]], headers: dict[str, str],
) -> dict[tuple[str, str], int]:
    return {
        (method, path): (await client.request(method, _address(path), headers=headers)).status_code for method, path in requests
    }


def test_every_route_demands_a_right_or_is_listed_as_open():
    unguarded = {route.path for route in HTTP_ROUTES if _demanded_right(route) is None}

    assert unguarded == set(OPEN_ROUTES)


def test_every_route_of_a_host_area_demands_host_access():
    weaker = [route.path for route in HTTP_ROUTES if route.path.startswith(HOST_AREAS) and _demanded_right(route) != "host"]

    assert weaker == []


@pytest.mark.parametrize(
    ("rights", "headers"),
    [
        pytest.param(("host", "login", "token"), {}, id="anonymous"),
        pytest.param(("token",), HOST | {"Authorization": "Bearer wrong"}, id="host-login-with-a-wrong-token"),
    ],
)
async def test_no_route_answers_without_the_login_or_token_it_demands(client, effects, rights, headers):
    requests = [request for right in rights for request in _requests(right)]

    let_in = {request: status for request, status in (await _answers(client, requests, headers)).items() if status != 401}

    assert let_in == {}
    assert effects == []


@pytest.mark.parametrize(
    ("headers", "exempt"),
    [
        pytest.param(GUEST | APP_PAGE, {}, id="login-without-host-access"),
        pytest.param(HOST | FOREIGN_PAGE, {}, id="page-of-another-site"),
        pytest.param(HOST | {"Origin": "null"}, {}, id="sandboxed-page"),
        pytest.param(HOST | FOREIGN_EMBED, EMBEDDED_ROUTES, id="embedded-by-another-site"),
    ],
)
async def test_every_host_route_refuses_before_anything_runs(client, effects, headers, exempt):
    requests = [(method, path) for method, path in _requests("host") if path not in exempt]

    let_in = {request: status for request, status in (await _answers(client, requests, headers)).items() if status != 403}

    assert let_in == {}
    assert effects == []


async def test_no_route_answers_a_login_that_is_not_approved(client, effects):
    requests = _requests("host") + _requests("login")

    let_in = {request: status for request, status in (await _answers(client, requests, UNAPPROVED)).items() if status != 403}

    assert let_in == {}
    assert effects == []


@pytest.mark.usefixtures("admitting_sockets")
@pytest.mark.parametrize("path", SOCKET_PATHS)
async def test_no_socket_opens_for_a_login_that_is_not_approved(effects, path):
    address = JUPYTER_SOCKET if path.startswith("/api/jupyter/") else _address(path)

    messages = await _socket_messages(address, UNAPPROVED | APP_PAGE)

    assert _is_refusal(messages), messages
    assert effects == []


@pytest.mark.parametrize("path", [*EMBEDDED_ROUTES, "/api/repo-map/explorer/"])
async def test_the_apps_images_and_frames_load_from_another_site(client, path):
    """The page is on localhost, Vercel or in the desktop app: the browser flags them cross-site and names no origin."""
    answer = await client.get(_address(path), headers=HOST | FOREIGN_EMBED)

    assert CROSS_SITE_REFUSED not in answer.text


async def _socket_messages(path: str, headers: dict[str, str]) -> list[dict[str, Any]]:
    """What the app sends to a client that opens *path* and leaves at once."""
    incoming: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    incoming.put_nowait({"type": "websocket.connect"})
    incoming.put_nowait({"type": "websocket.disconnect", "code": 1000})
    sent: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    scope = {
        "type": "websocket", "scheme": "ws", "path": path, "raw_path": path.encode(), "query_string": b"", "subprotocols": [],
        "headers": [(name.lower().encode(), value.encode()) for name, value in headers.items()],
        "extensions": {"websocket.http.response": {}},
    }
    async with asyncio.timeout(SOCKET_TIMEOUT_SECONDS):
        await app(scope, incoming.get, send)
    return sent


def _is_refusal(messages: list[dict[str, Any]]) -> bool:
    """Whether the socket was denied with 403, or closed as a policy violation before or right after it was accepted."""
    if messages and messages[0]["type"] == "websocket.http.response.start":
        return messages[0]["status"] == 403
    after_accept = [message for message in messages if message["type"] != "websocket.accept"]
    return [(message["type"], message.get("code")) for message in after_accept] == [("websocket.close", POLICY_VIOLATION)]


@pytest.fixture
def admitting_sockets(client, effects, monkeypatch) -> None:
    """Leave the login and origin check as the only reason to refuse a Neovim or plugin socket."""
    monkeypatch.setitem(app.dependency_overrides, get_file_roots, lambda: mounted_roots())
    monkeypatch.setitem(app.dependency_overrides, plugins.project_directory, lambda: None)
    monkeypatch.setattr(neovim, "is_neovim_installed", lambda: True)
    monkeypatch.setattr(plugins.plugins, "get_plugin", lambda *_args: effects.append("plugin"))


@pytest.mark.usefixtures("admitting_sockets")
@pytest.mark.parametrize("path", HOST_SOCKET_PATHS)
@pytest.mark.parametrize(
    "headers",
    [
        pytest.param(GUEST | APP_PAGE, id="login-without-host-access"),
        pytest.param(HOST | FOREIGN_PAGE, id="page-of-another-site"),
        pytest.param(HOST, id="no-origin"),
    ],
)
async def test_every_host_socket_refuses_before_anything_runs(effects, path, headers):
    address = JUPYTER_SOCKET if path.startswith("/api/jupyter/") else _address(path)

    messages = await _socket_messages(address, headers)

    assert _is_refusal(messages), messages
    assert effects == []


@pytest.mark.parametrize("origins", ["*", "https://app.example,*", ""])
def test_production_refuses_to_start_open_to_every_origin(monkeypatch, origins):
    monkeypatch.setenv("GIGACHAD_ENV", "production")
    monkeypatch.setenv("GIGACHAD_CORS_ORIGINS", origins)
    for name in ("config", "backend.server"):
        monkeypatch.delitem(sys.modules, name)

    with pytest.raises(RuntimeError, match="GIGACHAD_CORS_ORIGINS"):
        importlib.import_module("backend.server")
