"""The backend's lifespan starts the session sweep and stops it on shutdown."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

from fastapi.testclient import TestClient
import pytest

from backend import server
from lib import engine, extract_queue, jupyter_service, upstream, usage_report

SYNC_DEPENDENCIES = {
    server: [
        "widen_default_executor",
        "upgrade",
        "database_url",
        "reset_cancel",
        "get_postgres_pool",
        "kill_all_mineru_servers",
        "close_postgres_pool",
    ],
    server.ollama_models: ["sync_pi_provider"],
    server.repository_index: ["sweep_quietly"],
    usage_report: ["start"],
    engine: ["start_directory"],
}
ASYNC_DEPENDENCIES = {
    extract_queue: ["start", "stop"],
    usage_report: ["stop"],
    engine: ["stop_directory"],
    jupyter_service: ["aclose"],
    upstream: ["close_clients"],
}


@pytest.fixture
def sweep_calls(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace everything the lifespan starts or stops; return the fake session sweep."""
    for owner, names in SYNC_DEPENDENCIES.items():
        for name in names:
            monkeypatch.setattr(owner, name, MagicMock())
    for owner, names in ASYNC_DEPENDENCIES.items():
        for name in names:
            monkeypatch.setattr(owner, name, AsyncMock())
    monkeypatch.setattr(server, "reap_orphans", MagicMock(return_value=[]))
    monkeypatch.setattr(server, "stop_owned", MagicMock(return_value=[]))
    monkeypatch.setattr(server, "get_change_broker", MagicMock(return_value=AsyncMock()))
    sweep = MagicMock(start=MagicMock(), stop=AsyncMock())
    monkeypatch.setattr(server, "factory_sessions", sweep)
    return sweep


def test_the_session_sweep_starts_and_stops_with_the_backend(sweep_calls: MagicMock) -> None:
    with TestClient(server.app):
        pass

    sweep_calls.start.assert_called_once()
    assert sweep_calls.stop.await_count == 1
