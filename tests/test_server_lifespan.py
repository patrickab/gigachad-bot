"""Tests what the backend app's start and shutdown do: its background jobs run, and every route is built before serving."""

from collections.abc import Callable, Coroutine
from typing import Any

from fastapi import Request, Response
from fastapi.routing import APIRoute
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


@pytest.mark.usefixtures("running_jobs")
def test_the_start_builds_every_route_so_no_request_does(monkeypatch: pytest.MonkeyPatch) -> None:
    # FastAPI keeps built routes on the app for good: forget those an earlier test's start built
    for route in server.app.routes:
        if included_router := getattr(route, "original_router", None):
            included_router._mark_routes_changed()
    built_paths: list[str] = []
    get_route_handler = APIRoute.get_route_handler

    def build_and_note(route: APIRoute) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        built_paths.append(route.path)
        return get_route_handler(route)

    monkeypatch.setattr(APIRoute, "get_route_handler", build_and_note)

    with TestClient(server.app, base_url="http://localhost") as client:
        assert built_paths
        built_paths.clear()
        client.get("/nothing.js")
        assert built_paths == []
