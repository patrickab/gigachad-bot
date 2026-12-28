from fastapi.testclient import TestClient
import pytest

from backend import server
from tests.support.server_lifespan import EVERY_JOB, running_jobs_fixture  # noqa: F401
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

JOBS_OF_A_PREVIEW = {"factory_sessions.sweep_forever", "workspace_follow_ups.carry_on_forever"}
PRODUCTION_ONLY = {"settings_sync.sync_forever", "login_sync.sync_forever", "claude_accounts.leave_used_up_forever"}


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
    running_jobs: list[str], monkeypatch: pytest.MonkeyPatch, environment: dict[str, str], expected_jobs: set[str]
) -> None:
    monkeypatch.delenv("GIGACHAD_ENV", raising=False)
    monkeypatch.delenv("FACTORY_SANDBOX_ENV", raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    with TestClient(server.app):
        assert sorted(running_jobs) == sorted(expected_jobs)

    assert running_jobs == []
