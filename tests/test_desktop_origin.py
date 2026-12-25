"""The desktop app's origin is trusted by CORS and `is_trusted_origin` even when the exact CORS list does not name it."""

from __future__ import annotations

import importlib
import sys

from fastapi.testclient import TestClient
import pytest

DESKTOP_ORIGIN = "tauri://localhost"
LISTED_ORIGIN = "https://host.tailnet.ts.net"


@pytest.fixture
def exact_list_modules(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GIGACHAD_CORS_ORIGINS", LISTED_ORIGIN)
    for name in ("config", "backend.websocket_origin", "backend.server"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield importlib.import_module("backend.websocket_origin"), importlib.import_module("backend.server")
    for name in ("config", "backend.websocket_origin", "backend.server"):
        sys.modules.pop(name, None)


def test_desktop_origin_trusted_with_exact_list(exact_list_modules) -> None:
    websocket_origin, server = exact_list_modules
    client = TestClient(server.app, headers={"Host": "localhost"})
    preflight = client.options(
        "/api/health", headers={"Origin": DESKTOP_ORIGIN, "Access-Control-Request-Method": "GET"}
    )
    simple = client.get("/api/health", headers={"Origin": DESKTOP_ORIGIN})

    assert preflight.headers["access-control-allow-origin"] == DESKTOP_ORIGIN
    assert simple.headers["access-control-allow-origin"] == DESKTOP_ORIGIN
    assert websocket_origin.is_trusted_origin(DESKTOP_ORIGIN)
    assert websocket_origin.is_trusted_origin(LISTED_ORIGIN)
    assert not websocket_origin.is_trusted_origin("https://evil.example")
    refused = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in refused.headers
