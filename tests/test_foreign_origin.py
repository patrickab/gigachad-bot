"""The backend app refuses every HTTP request of an untrusted `Origin` before its route runs, on the real app."""

from collections.abc import Callable, Iterator
import importlib
import sys

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from backend.identity import get_request_identity
from backend.routes import deploy, terminal
from backend.routes.deps import get_file_roots
from tests.support.file_roots import mounted_roots
from tests.support.routes import request_identity

REDEPLOY = ("POST", "/api/deploy/redeploy")
READ_ROOTS = ("GET", "/api/fileroots/enabled")
ROUTES = pytest.mark.parametrize("route", [REDEPLOY, READ_ROOTS], ids=["change", "read"])

LISTED_PAGE = "https://host.tailnet.ts.net"
LOOPBACK_PAGE = "http://localhost:2999"
DESKTOP_APP = "tauri://localhost"
FOREIGN_PAGE = "https://evil.example"
RELOADED_MODULES = ("config", "backend.websocket_origin", "backend.server")


@pytest.fixture
def ran(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """What the two routes ran; the redeploy command is never started."""
    ran: list[str] = []

    class StartedRedeploy:
        returncode = 0

        async def communicate(self) -> tuple[None, bytes]:
            return None, b""

    async def start_redeploy(*_command: str, **_pipes: int) -> StartedRedeploy:
        ran.append("redeploy")
        return StartedRedeploy()

    monkeypatch.setattr(deploy.asyncio, "create_subprocess_exec", start_redeploy)
    return ran


@pytest.fixture
def make_client(monkeypatch: pytest.MonkeyPatch, ran: list[str]) -> Iterator[Callable[[str], TestClient]]:
    """Build a signed-in client of the real app, imported anew with the given `GIGACHAD_CORS_ORIGINS`."""

    def read_roots() -> object:
        ran.append("read")
        return mounted_roots()

    def make(cors_origins: str) -> TestClient:
        monkeypatch.setenv("GIGACHAD_CORS_ORIGINS", cors_origins)
        for name in RELOADED_MODULES:
            monkeypatch.delitem(sys.modules, name, raising=False)
        app: FastAPI = importlib.import_module("backend.server").app
        app.dependency_overrides[get_request_identity] = request_identity
        app.dependency_overrides[get_file_roots] = read_roots
        return TestClient(app, headers={"Host": "localhost"})

    yield make
    for name in RELOADED_MODULES:
        sys.modules.pop(name, None)


def _request(client: TestClient, route: tuple[str, str], origin: str | None):
    return client.request(*route, headers={"Origin": origin} if origin is not None else {})


@ROUTES
@pytest.mark.parametrize("cors_origins", [LISTED_PAGE, "*"], ids=["exact-list", "default"])
@pytest.mark.parametrize("origin", [FOREIGN_PAGE, "null", "", "http://["])
def test_an_untrusted_origin_is_refused_before_the_route_runs(make_client, ran, cors_origins, route, origin):
    assert _request(make_client(cors_origins), route, origin).status_code == 403
    assert ran == []


@ROUTES
@pytest.mark.parametrize(
    ("cors_origins", "origin"),
    [
        (LISTED_PAGE, LISTED_PAGE), (LISTED_PAGE, DESKTOP_APP), (LISTED_PAGE, None),
        ("*", LOOPBACK_PAGE), ("*", "http://127.0.0.1:8100"), ("*", DESKTOP_APP), ("*", None),
    ],
)
def test_the_apps_own_pages_and_scripts_reach_the_route(make_client, ran, cors_origins, route, origin):
    assert _request(make_client(cors_origins), route, origin).is_success
    assert len(ran) == 1


def test_an_exact_list_does_not_trust_loopback_pages(make_client):
    assert _request(make_client(LISTED_PAGE), READ_ROOTS, LOOPBACK_PAGE).status_code == 403


def test_a_preflight_is_answered_by_cors(make_client):
    client = make_client(LISTED_PAGE)
    ask = {"Access-Control-Request-Method": "PUT"}

    listed = client.options("/api/fileroots/enabled", headers={"Origin": LISTED_PAGE, **ask})
    foreign = client.options("/api/fileroots/enabled", headers={"Origin": FOREIGN_PAGE, **ask})

    assert (listed.status_code, listed.headers["access-control-allow-origin"]) == (200, LISTED_PAGE)
    assert foreign.status_code == 400
    assert "access-control-allow-origin" not in foreign.headers


def test_a_refusal_does_not_let_the_foreign_page_read_it(make_client):
    refusal = _request(make_client(LISTED_PAGE), READ_ROOTS, FOREIGN_PAGE)

    assert "access-control-allow-origin" not in refusal.headers


def test_a_socket_connects_from_a_trusted_page(make_client):
    client = make_client("*")

    with client.websocket_connect("/api/terminal/session", headers={"Origin": LOOPBACK_PAGE}) as socket:
        socket.send_json({"type": "not-open"})
        closed = socket.receive()

    assert closed["type"] == "websocket.close"
    assert closed["code"] != terminal.POLICY_VIOLATION
