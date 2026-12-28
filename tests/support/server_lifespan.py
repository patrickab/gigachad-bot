"""The lifespan of the real backend app with its background work replaced. Imports the backend, so only for `tests/`."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend import server
from lib.content import extract_queue
from lib.foundation import upstream
from lib.host_programs import jupyter_service
from lib.threads import engine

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


def _fake_job(name: str, running: list[str]) -> Callable[..., Coroutine[Any, Any, None]]:
    async def job(*_: object) -> None:
        running.append(name)
        try:
            await asyncio.Event().wait()
        finally:
            running.remove(name)

    return job


@pytest.fixture(name="running_jobs")
def running_jobs_fixture(monkeypatch: pytest.MonkeyPatch) -> list[str]:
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
