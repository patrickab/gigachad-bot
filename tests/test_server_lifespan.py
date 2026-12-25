"""The backend's lifespan starts its sweeps, the usage refresh and the workspace follow-ups and stops them on shutdown.

Every background job is replaced: the real plan start sweep would start due plans through the host's factory.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

from fastapi.testclient import TestClient
import pytest

from backend import server
from lib import engine, extract_queue, jupyter_service, upstream

SYNC_DEPENDENCIES = {
    server: [
        "widen_default_executor",
        "upgrade",
        "database_url",
        "reset_cancel",
        "get_postgres_pool",
        "cancel_parses",
        "close_postgres_pool",
    ],
    server.ollama_models: ["sync_pi_provider"],
    server.repository_index: ["sweep_quietly"],
    engine: ["start_directory"],
}
ASYNC_DEPENDENCIES = {
    extract_queue: ["start", "stop"],
    engine: ["stop_directory"],
    jupyter_service: ["aclose"],
    upstream: ["close_clients"],
}

SWEEPS = (
    "factory_sessions", "preview_cleanup", "plan_starts", "usage_report",
    "settings_sync", "usage_sync", "login_sync", "workspace_follow_ups",
)
SWEEPS_OFF_IN_A_PREVIEW = ("preview_cleanup", "plan_starts", "usage_report", "settings_sync", "usage_sync", "login_sync")


@pytest.fixture
def sweep_calls(monkeypatch: pytest.MonkeyPatch) -> dict[str, MagicMock]:
    """Replace everything the lifespan starts or stops; return the fake sweeps by module name."""
    for owner, names in SYNC_DEPENDENCIES.items():
        for name in names:
            monkeypatch.setattr(owner, name, MagicMock())
    for owner, names in ASYNC_DEPENDENCIES.items():
        for name in names:
            monkeypatch.setattr(owner, name, AsyncMock())
    monkeypatch.setattr(server, "reap_orphans", MagicMock(return_value=[]))
    monkeypatch.setattr(server, "stop_owned", MagicMock(return_value=[]))
    monkeypatch.setattr(server, "get_change_broker", MagicMock(return_value=AsyncMock()))
    sweeps = {name: MagicMock(start=MagicMock(), stop=AsyncMock()) for name in SWEEPS}
    for name, sweep in sweeps.items():
        monkeypatch.setattr(server, name, sweep)
    return sweeps


@pytest.mark.parametrize("name", SWEEPS)
def test_a_sweep_starts_and_stops_with_the_backend(
    sweep_calls: dict[str, MagicMock], monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setenv("GIGACHAD_ENV", "production")
    sweep = sweep_calls[name]
    with TestClient(server.app):
        sweep.start.assert_called_once()
        assert sweep.stop.await_count == 0

    assert sweep.stop.await_count == 1


def test_a_previews_backend_starts_no_usage_refresh_no_preview_cleanup_and_no_plans(
    sweep_calls: dict[str, MagicMock], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GIGACHAD_ENV", "production")
    monkeypatch.setenv("FACTORY_SANDBOX_ENV", "")
    with TestClient(server.app):
        for name in SWEEPS_OFF_IN_A_PREVIEW:
            sweep_calls[name].start.assert_not_called()
        sweep_calls["factory_sessions"].start.assert_called_once()


def test_development_reads_the_other_hosts_usage_but_exchanges_nothing(
    sweep_calls: dict[str, MagicMock], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GIGACHAD_ENV", "development")
    with TestClient(server.app):
        sweep_calls["usage_sync"].start.assert_called_once()
        sweep_calls["settings_sync"].start.assert_not_called()
        sweep_calls["login_sync"].start.assert_not_called()


def test_only_production_exchanges_settings_with_the_other_hosts(
    sweep_calls: dict[str, MagicMock], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GIGACHAD_ENV", raising=False)
    with TestClient(server.app):
        sweep_calls["settings_sync"].start.assert_not_called()
        sweep_calls["usage_sync"].start.assert_not_called()
        sweep_calls["login_sync"].start.assert_not_called()
