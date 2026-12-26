"""The app's origins are trusted by CORS and `is_trusted_origin` even when the exact CORS list does not name it."""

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
