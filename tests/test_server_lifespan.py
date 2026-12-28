"""The backend's lifespan starts the background jobs its environment allows and ends them on shutdown.

Every background job is replaced: the real plan start sweep would start due plans through the host's factory.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

from fastapi.testclient import TestClient
import pytest

from backend import server
from lib.content import extract_queue
from lib.foundation import upstream
from lib.host_programs import jupyter_service
from lib.threads import engine
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

SYNC_DEPENDENCIES = {
    server: [
        "widen_default_executor",
        "upgrade",
        "database_url",
        "reset_cancel",
        "get_postgres_pool",
        "cancel_jobs",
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

EVERY_JOB = {
    "factory_sessions.sweep_forever",
    "preview_cleanup.clean_up_forever",
    "preview_cleanup.maintain_app_slots_forever",
    "plan_starts.sweep_forever",
    "usage_report.refresh_forever",
    "request_records.compact_forever",
    "request_records.export_factory_figures_forever",
    "usage_sync.pull_forever",
    "settings_sync.sync_forever",
    "login_sync.sync_forever",
    "claude_accounts.leave_used_up_forever",
    "workspace_follow_ups.carry_on_forever",
}
JOBS_OF_A_PREVIEW = {"factory_sessions.sweep_forever", "workspace_follow_ups.carry_on_forever"}
PRODUCTION_ONLY = {"settings_sync.sync_forever", "login_sync.sync_forever", "claude_accounts.leave_used_up_forever"}


def _fake_job(name: str, running: list[str]) -> Callable[..., Coroutine[Any, Any, None]]:
    async def job(*_: object) -> None:
        running.append(name)
        try:
            await asyncio.Event().wait()
        finally:
            running.remove(name)

    return job


@pytest.fixture
def sweep_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace everything the lifespan starts or stops; return the names of the fake jobs that run right now."""
    for owner, names in SYNC_DEPENDENCIES.items():
        for name in names:
            monkeypatch.setattr(owner, name, MagicMock())
    for owner, names in ASYNC_DEPENDENCIES.items():
        for name in names:
            monkeypatch.setattr(owner, name, AsyncMock())
    monkeypatch.setattr(server, "reap_orphans", MagicMock(return_value=[]))
    monkeypatch.setattr(server, "stop_owned", MagicMock(return_value=[]))
    monkeypatch.setattr(server, "get_change_broker", MagicMock(return_value=AsyncMock()))
    running: list[str] = []
    for name in EVERY_JOB:
        module, function = name.split(".")
        monkeypatch.setattr(getattr(server, module), function, _fake_job(name, running))
    return running


@pytest.mark.parametrize(
    ("environment", "expected_jobs"),
    [
        ({"GIGACHAD_ENV": "production"}, EVERY_JOB),
        ({"GIGACHAD_ENV": "development"}, EVERY_JOB - PRODUCTION_ONLY),
        ({}, EVERY_JOB - PRODUCTION_ONLY - {"usage_sync.pull_forever"}),
        ({"GIGACHAD_ENV": "production", "FACTORY_SANDBOX_ENV": ""}, JOBS_OF_A_PREVIEW),
    ],
    ids=["production", "development", "neither", "preview"],
)
def test_the_jobs_of_an_environment_run_until_shutdown(
    sweep_calls: list[str], monkeypatch: pytest.MonkeyPatch, environment: dict[str, str], expected_jobs: set[str]
) -> None:
    monkeypatch.delenv("GIGACHAD_ENV", raising=False)
    monkeypatch.delenv("FACTORY_SANDBOX_ENV", raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    with TestClient(server.app):
        assert sorted(sweep_calls) == sorted(expected_jobs)

    assert sweep_calls == []
