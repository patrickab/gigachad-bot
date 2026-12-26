"""The backend app answers only to host names it knows, on the real app: a DNS rebinding page forges the identity headers."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest
from starlette.websockets import WebSocketDisconnect

from backend import identity, server, websocket_origin
from backend.identity import CAPABILITIES_HEADER, HOST_CAPABILITY
from backend.routes import terminal
from backend.routes.deps import get_file_roots
from tests.support.file_roots import mounted_roots
from tests.support.reimported_server import reimport_server_fixture  # noqa: F401
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401
from tests.test_server_lifespan import sweep_calls  # noqa: F401

LOGIN = "owner@example.test"
FORGED = {"Tailscale-User-Login": LOGIN, CAPABILITIES_HEADER: f'{{"{HOST_CAPABILITY}": [{{}}]}}'}
HTTP_ROUTE = "/api/fileroots/browse"
SOCKET = "/api/terminal/session"
TRUSTED_PAGE = {"Origin": "http://localhost:2999"}

MACHINE_FILE = "name: workstation\ntailnet: example-1234.ts.net\n"
MACHINE_HOST = "workstation.example-1234.ts.net"
LISTED_ADDRESS = "https://app.example:9443"


@pytest.fixture
def machine_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "machine.yaml"
    path.write_text(MACHINE_FILE)
    monkeypatch.setenv("GIGACHAD_MACHINE_FILE", str(path))
    return path


@pytest.fixture
def signed_in(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[str]:
    """The logins the app resolved. Host folders are read from an empty home."""
    logins: list[str] = []

    def resolve_user(_pool: object, login: str, _device_id: object) -> object:
        logins.append(login)
        return uuid4()

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(identity, "resolve_user", resolve_user)
    monkeypatch.setattr(identity, "get_postgres_pool", lambda: None)
    return logins


@pytest.fixture
def started_app(machine_file, signed_in, sweep_calls, monkeypatch):  # noqa: F811
    """Start the real app, its background work replaced, for a client that sends the forged headers.

    The override comes after the start: with one set, FastAPI analyses every dependency of the app again while it starts.
    """

    @contextmanager
    def start() -> Iterator[TestClient]:
        with TestClient(server.app, headers=FORGED) as client:
            monkeypatch.setitem(server.app.dependency_overrides, get_file_roots, mounted_roots)
            yield client

    return start


def test_an_unknown_host_reaches_no_http_route(started_app, signed_in):
    with started_app() as client:
        refusal = client.get(HTTP_ROUTE, headers={"Host": "evil.example:8002"})

    assert refusal.status_code == 403
    assert "evil.example" in refusal.json()["detail"]
    assert "GIGACHAD_CORS_ORIGINS" in refusal.json()["detail"]
    assert signed_in == []


def _close_code(client: TestClient, host: str) -> int:
    """The code the terminal socket closes with after a first message that opens nothing."""
    try:
        with client.websocket_connect(SOCKET, headers={"Host": host, **TRUSTED_PAGE}) as socket:
            socket.send_json({"type": "not-open"})
            return socket.receive()["code"]
    except WebSocketDisconnect as refused:
        return refused.code


def test_an_unknown_host_reaches_no_socket(started_app, signed_in):
    with started_app() as client:
        assert _close_code(client, "evil.example:8002") == terminal.POLICY_VIOLATION
        assert signed_in == []

        assert _close_code(client, MACHINE_HOST) != terminal.POLICY_VIOLATION
        assert signed_in == [LOGIN]


@pytest.mark.parametrize(
    ("host", "status"),
    [
        ("localhost", 200), ("LOCALHOST:8001", 200), ("127.0.0.1", 200), ("127.0.0.1:8002", 200), ("[::1]", 200), ("[::1]:8002", 200),
        ("app.example", 200), ("App.Example:9443", 200),
        (MACHINE_HOST, 200), (f"{MACHINE_HOST.upper()}:8447", 200),
        ("other.example-1234.ts.net", 403), ("workstation.other-5678.ts.net", 403), ("workstation", 403),
        (f"{MACHINE_HOST}.evil.example", 403), ("localhost.evil.example", 403),
        ("192.168.1.5:8001", 403), ("100.64.0.1", 403), ("*", 403), ("[", 403), ("", 403),
    ],
)  # fmt: skip
def test_only_known_hosts_are_answered(started_app, monkeypatch, host, status):
    monkeypatch.setattr(websocket_origin, "CORS_ORIGINS", [LISTED_ADDRESS])

    with started_app() as client:
        assert client.get(HTTP_ROUTE, headers={"Host": host}).status_code == status


def test_the_default_origin_list_adds_no_host(started_app, monkeypatch):
    monkeypatch.setattr(websocket_origin, "CORS_ORIGINS", ["*"])

    with started_app() as client:
        assert client.get(HTTP_ROUTE, headers={"Host": "app.example"}).status_code == 403


def test_without_a_tailnet_the_machines_name_is_unknown(started_app, machine_file):
    machine_file.write_text("name: workstation\n")

    with started_app() as client:
        assert client.get(HTTP_ROUTE, headers={"Host": MACHINE_HOST}).status_code == 403
        assert client.get(HTTP_ROUTE, headers={"Host": "workstation"}).status_code == 403
        assert client.get(HTTP_ROUTE, headers={"Host": "localhost"}).status_code == 200


@pytest.mark.parametrize("failure", ["refused file", "no bun"])
def test_unreadable_machine_settings_leave_the_other_hosts_working(
    started_app, machine_file, monkeypatch, caplog, tmp_path, failure
):
    monkeypatch.setattr(websocket_origin, "CORS_ORIGINS", [LISTED_ADDRESS])
    if failure == "refused file":
        machine_file.write_text("tailnet: 5\n")
        reason = str(machine_file)
    else:
        monkeypatch.setenv("PATH", str(tmp_path))
        reason = "exit code 127"

    with started_app() as client:
        answers = {
            host: client.get(HTTP_ROUTE, headers={"Host": host}).status_code for host in ("localhost", "app.example", MACHINE_HOST)
        }

    assert answers == {"localhost": 200, "app.example": 200, MACHINE_HOST: 403}
    assert reason in caplog.text


def test_a_listed_page_can_read_the_refusal(reimport_server):
    client = TestClient(reimport_server(LISTED_ADDRESS).app)

    refusal = client.get("/healthz", headers={"Host": "unlisted.example", "Origin": LISTED_ADDRESS})

    assert refusal.status_code == 403
    assert refusal.headers["access-control-allow-origin"] == LISTED_ADDRESS
