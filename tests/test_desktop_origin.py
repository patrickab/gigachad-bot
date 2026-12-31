from __future__ import annotations

from fastapi.testclient import TestClient
import pytest

from tests.support.reimported_server import reimport_server_fixture  # noqa: F401
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

LISTED_ORIGIN = "https://host.tailnet.ts.net"


@pytest.mark.parametrize("app_origin", ["tauri://localhost", "https://tauri.localhost"])
def test_app_origin_trusted_with_exact_list(reimport_server, app_origin: str) -> None:
    server = reimport_server(LISTED_ORIGIN)
    from backend import websocket_origin  # the module the reimported server uses

    client = TestClient(server.app, headers={"Host": "localhost"})
    preflight = client.options(
        "/api/health", headers={"Origin": app_origin, "Access-Control-Request-Method": "GET"}
    )
    simple = client.get("/api/health", headers={"Origin": app_origin})

    assert preflight.headers["access-control-allow-origin"] == app_origin
    assert simple.headers["access-control-allow-origin"] == app_origin
    assert websocket_origin.is_trusted_origin(app_origin)
    assert websocket_origin.is_trusted_origin(LISTED_ORIGIN)
    assert not websocket_origin.is_trusted_origin("http://tauri.localhost")
    assert not websocket_origin.is_trusted_origin("https://evil.example")
    refused = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in refused.headers


def test_foreign_origin_reads_the_revision_of_an_answer(reimport_server) -> None:
    client = TestClient(reimport_server(LISTED_ORIGIN).app, headers={"Host": "localhost"})
    answer = client.get("/api/health", headers={"Origin": LISTED_ORIGIN})

    exposed_headers = answer.headers["access-control-expose-headers"].lower().split(", ")
    assert "etag" in exposed_headers
