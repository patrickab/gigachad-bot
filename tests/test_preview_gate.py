import asyncio
import threading

import httpx
import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from websockets.asyncio.server import ServerConnection, serve

from backend import preview_gate
from backend.identity import HOST_CAPABILITY
from lib.foundation.addresses import address, tailnet_port
from lib.previews import preview_runtime

OWNER = "owner@example.com"
GRANTED = f'{{"{HOST_CAPABILITY}":[{{}}]}}'
MACHINE_FILE = "name: gigachad-backend\ntailnet: tail.ts.net\n"
HOST = f"gigachad-backend.tail.ts.net:{tailnet_port('previewGate')}"
GATE_PORT = address("shared", "previewGate").port
BACKEND = address("development", "backend")
TAILNET = {"host": HOST, "origin": f"https://{HOST}", "tailscale-user-login": OWNER, "tailscale-app-capabilities": GRANTED}


@pytest.fixture(autouse=True)
def machine_file(tmp_path, monkeypatch) -> None:
    """A machine whose Tailscale name is the host of `HOST`."""
    path = tmp_path / "machine.yaml"
    path.write_text(MACHINE_FILE)
    monkeypatch.setenv("GIGACHAD_MACHINE_FILE", str(path))


class _StreamedBody(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b"ok"


@pytest.fixture
def upstream(monkeypatch) -> list[httpx.Request]:
    """The requests that reached a preview."""
    monkeypatch.delenv("GIGACHAD_ENV", raising=False)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, stream=_StreamedBody())

    monkeypatch.setattr(preview_gate, "_transport", httpx.MockTransport(handler))
    return seen


def _request(method: str, path: str, headers: dict[str, str], **kwargs) -> httpx.Response:
    with TestClient(preview_gate.app) as client:
        return client.request(method, path, headers=headers, **kwargs)


@pytest.mark.parametrize("dropped", ["tailscale-user-login", "tailscale-app-capabilities"])
def test_refuses_tailnet_requests_without_a_host_login(upstream, dropped):
    response = _request("GET", "/preview/8101/", {name: value for name, value in TAILNET.items() if name != dropped})

    assert response.status_code == 403
    assert upstream == []


@pytest.mark.parametrize(
    ("host", "status"),
    [
        (HOST, 200), (f"127.0.0.1:{GATE_PORT}", 200), (f"localhost:{GATE_PORT}", 200),
        (f"evil.example:{GATE_PORT}", 403), ("other.tail.ts.net", 403),
    ],
)  # fmt: skip
def test_only_known_hosts_reach_a_preview(upstream, host, status):
    # A DNS rebinding page is same-origin with the name it was opened at and can forge both identity headers
    response = _request("GET", "/preview/8101/", TAILNET | {"host": host, "origin": f"https://{host}"})

    assert response.status_code == status
    assert len(upstream) == (status == 200)


def test_lets_the_local_dev_login_through_without_tailnet_headers(upstream, monkeypatch):
    monkeypatch.setenv("GIGACHAD_ENV", "development")
    monkeypatch.setenv("GIGACHAD_DEV_USER", "dev")

    assert _request("GET", "/preview/8101/", {"host": f"127.0.0.1:{GATE_PORT}"}).status_code == 200
    # DNS rebinding: a foreign name that resolves to loopback
    assert _request("GET", "/preview/8101/", {"host": f"evil.example:{GATE_PORT}"}).status_code == 403

    monkeypatch.setenv("GIGACHAD_DEV_USER", "")
    assert _request("GET", "/preview/8101/", {"host": f"127.0.0.1:{GATE_PORT}"}).status_code == 403


@pytest.mark.parametrize(
    ("method", "headers", "status"),
    [
        ("GET", {"origin": "https://evil.example"}, 403),
        ("POST", {"origin": "https://evil.example"}, 403),
        ("POST", {"origin": "null"}, 403),
        # The app itself, on another port of the same host
        ("POST", {"origin": "https://gigachad-backend.tail.ts.net"}, 403),
        ("GET", {"sec-fetch-site": "cross-site", "sec-fetch-mode": "no-cors"}, 403),
        ("GET", {"sec-fetch-site": "same-site", "sec-fetch-mode": "navigate"}, 200),
        ("GET", {"sec-fetch-site": "same-origin", "sec-fetch-mode": "cors"}, 200),
        ("POST", {}, 200),
    ],
)
def test_other_sites_may_only_navigate_to_a_preview(upstream, method, headers, status):
    login = {name: value for name, value in TAILNET.items() if name != "origin"}

    assert _request(method, "/preview-api/8101/api/chats", login | headers).status_code == status
    assert len(upstream) == (status == 200)


def test_frontend_paths_keep_their_base_path_and_reach_the_preview_as_its_own_origin(upstream):
    response = _request("GET", "/preview/8101/_next/a%2Fb.js?v=1", TAILNET)

    assert response.text == "ok"
    forwarded = upstream[0]
    assert forwarded.url.netloc == b"127.0.0.1:8101"
    assert forwarded.url.raw_path == b"/preview/8101/_next/a%2Fb.js?v=1"
    assert forwarded.headers["host"] == "127.0.0.1:8101"
    assert forwarded.headers["origin"] == "http://127.0.0.1:8101"
    assert "tailscale-user-login" not in forwarded.headers
    assert "tailscale-app-capabilities" not in forwarded.headers


def test_backend_paths_lose_their_prefix(upstream):
    _request("POST", "/preview-api/8101/api/chats?x=1", TAILNET, json={"title": "Fourier"})

    forwarded = upstream[0]
    assert forwarded.url.netloc == b"127.0.0.1:8101"
    assert forwarded.url.raw_path == b"/api/chats?x=1"
    assert forwarded.content == b'{"title":"Fourier"}'


@pytest.mark.parametrize("path", ["/", f"/preview/{BACKEND.port}/api/config", "/preview-api/22/", "/preview/8101x/", "/api/config"])
def test_reaches_nothing_but_preview_ports(upstream, path):
    response = _request("GET", path, TAILNET)

    assert response.status_code == 404
    assert upstream == []


def test_reports_a_stopped_preview_as_bad_gateway(monkeypatch):
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    monkeypatch.delenv("GIGACHAD_ENV", raising=False)
    monkeypatch.setattr(preview_gate, "_transport", httpx.MockTransport(refuse))

    assert _request("GET", "/preview/8101/", TAILNET).status_code == 502


@pytest.fixture
def echo_preview(monkeypatch):
    """The port of a preview whose WebSocket answers each message with its path, origin and the message."""
    monkeypatch.delenv("GIGACHAD_ENV", raising=False)
    loop = asyncio.new_event_loop()
    stopped = asyncio.Event()
    started: list[int] = []
    ready = threading.Event()

    async def echo(connection: ServerConnection) -> None:
        request = connection.request
        async for message in connection:
            await connection.send(f"{request.path} {request.headers['origin']} {message}")

    async def run() -> None:
        async with serve(echo, "127.0.0.1", 0) as server:
            started.append(server.sockets[0].getsockname()[1])
            ready.set()
            await stopped.wait()

    thread = threading.Thread(target=loop.run_until_complete, args=(run(),), daemon=True)
    thread.start()
    ready.wait(5)
    monkeypatch.setattr(preview_gate, "PREVIEW_PORTS", range(started[0], started[0] + 1))
    yield started[0]
    loop.call_soon_threadsafe(stopped.set)
    thread.join(5)


def test_relays_websockets_both_ways(echo_preview):
    with (
        TestClient(preview_gate.app) as client,
        client.websocket_connect(f"/preview-api/{echo_preview}/api/terminal/session?x=1", headers=TAILNET) as websocket,
    ):
        websocket.send_text("hello")

        assert websocket.receive_text() == f"/api/terminal/session?x=1 http://127.0.0.1:{echo_preview} hello"


def test_refuses_websockets_without_a_host_login(echo_preview):
    with (
        TestClient(preview_gate.app) as client,
        pytest.raises(WebSocketDisconnect) as refused,
        client.websocket_connect(f"/preview-api/{echo_preview}/api/terminal/session", headers={"host": HOST}),
    ):
        pass

    assert refused.value.code == 1008


def test_refuses_websockets_of_an_unknown_host_without_contacting_the_preview(echo_preview, monkeypatch):
    contacted: list[str] = []

    async def record(url: str, **_options: object) -> None:
        contacted.append(url)
        raise OSError

    monkeypatch.setattr(preview_gate, "connect", record)
    host = f"evil.example:{GATE_PORT}"
    with (
        TestClient(preview_gate.app) as client,
        pytest.raises(WebSocketDisconnect) as refused,
        client.websocket_connect(
            f"/preview-api/{echo_preview}/api/terminal/session", headers=TAILNET | {"host": host, "origin": f"http://{host}"}
        ),
    ):
        pass

    assert refused.value.code == 1008
    assert contacted == []


@pytest.mark.parametrize("origin", ["https://evil.example", "null", None])
def test_refuses_websockets_of_other_sites(echo_preview, origin):
    headers = {name: value for name, value in TAILNET.items() if name != "origin"} | ({"origin": origin} if origin else {})
    with (
        TestClient(preview_gate.app) as client,
        pytest.raises(WebSocketDisconnect) as refused,
        client.websocket_connect(f"/preview-api/{echo_preview}/api/terminal/session", headers=headers),
    ):
        pass

    assert refused.value.code == 1008


def test_preview_urls_move_onto_the_gate(monkeypatch):
    monkeypatch.setenv("GIGACHAD_PREVIEW_URL", f"https://{HOST}/")

    assert preview_runtime.through_gate("http://127.0.0.1:8101/preview/8101") == f"https://{HOST}/preview/8101"
    assert preview_runtime.through_gate("http://127.0.0.1:8101/preview/8101/?open=abc") == f"https://{HOST}/preview/8101/?open=abc"
    # Not a preview port, and a preview that never got a URL
    assert preview_runtime.through_gate(f"{BACKEND.url}/api") == f"{BACKEND.url}/api"
    assert preview_runtime.through_gate("") == ""


@pytest.mark.parametrize(
    ("destination", "content_type", "has_picker"),
    [("iframe", "text/html; charset=utf-8", True), ("document", "text/html", False), ("iframe", "application/pdf", False)],
)
def test_only_a_framed_page_gets_the_picker(monkeypatch, destination, content_type, has_picker):
    page = b"<html><body>page</body></html>"
    accepted: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        accepted.append(request.headers.get("accept-encoding"))
        headers = {"content-type": content_type, "content-length": str(len(page))}
        return httpx.Response(200, headers=headers, stream=httpx.ByteStream(page))

    monkeypatch.setattr(preview_gate, "_transport", httpx.MockTransport(handler))

    response = _request("GET", "/preview/8101/", TAILNET | {"sec-fetch-dest": destination, "accept-encoding": "gzip"})

    assert response.content == page + (preview_gate._PICKER_TAG if has_picker else b"")
    assert accepted == ["identity" if destination == "iframe" else "gzip"]


def test_picker_script_needs_a_host_login(upstream):
    without_login = {name: value for name, value in TAILNET.items() if name != "tailscale-user-login"}

    assert _request("GET", preview_gate.PICKER_PATH, without_login).status_code == 403
    assert "__" not in _request("GET", preview_gate.PICKER_PATH, TAILNET).text.replace("__reactFiber$", "")
    assert upstream == []


def test_copy_page_is_the_gates_own_and_names_the_apps_origins(upstream, monkeypatch):
    monkeypatch.setattr(preview_gate, "CORS_ORIGINS", ["https://app.example", "</script>"])
    navigation = TAILNET | {"sec-fetch-site": "cross-site", "sec-fetch-mode": "navigate"}
    del navigation["origin"]

    response = _request("GET", preview_gate.COPY_PATH, navigation)

    assert response.status_code == 200
    assert '"https://app.example"' in response.text
    assert response.text.count("</script>") == 1
    assert upstream == []
    without_login = {name: value for name, value in navigation.items() if name != "tailscale-user-login"}
    assert _request("GET", preview_gate.COPY_PATH, without_login).status_code == 403
    assert _request("GET", preview_gate.COPY_PATH, navigation | {"sec-fetch-mode": "cors"}).status_code == 403
