"""The background sweep has the factory start due plans and wake its explainers; the factory call is fake."""

import asyncio
from collections.abc import Callable
from typing import Any

import pytest

from lib.factory_client import factory_cli, plan_starts
from lib.factory_client.factory_cli import FactoryCallError

REPOSITORIES = ["/repos/first", "/repos/second", "/repos/third"]


def _refused_by_an_older_release() -> dict[str, Any]:
    raise FactoryCallError("invalid", "plans.start: plan is required")


def _unknown_answer() -> dict[str, Any]:
    return {"declared": []}


def _failed_plan() -> dict[str, Any]:
    return {"due": [{"plan": "search", "declared": [], "error": "The plan has an open question."}]}


@pytest.mark.parametrize("first_answer", [_refused_by_an_older_release, _unknown_answer, _failed_plan])
def test_every_repository_is_asked_also_when_an_earlier_one_fails(
    monkeypatch: pytest.MonkeyPatch, first_answer: Callable[[], dict[str, Any]]
) -> None:
    asked_repositories: list[str] = []

    async def factory_call(action: str, params: dict[str, Any], origin: str | None = None) -> dict[str, Any]:
        assert origin is None
        if action == "repos.list":
            assert params == {}
            return {"repos": REPOSITORIES}
        assert action == "plans.start"
        assert params.keys() == {"repo"}
        asked_repositories.append(params["repo"])
        if params["repo"] == REPOSITORIES[0]:
            return first_answer()
        return {"due": [{"plan": "export", "declared": ["wave-1"], "error": None}]}

    monkeypatch.setattr(factory_cli, "factory_call", factory_call)

    asyncio.run(plan_starts.sweep())

    assert asked_repositories == REPOSITORIES


def test_a_repository_failure_is_logged_again_only_after_a_change(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    failure_per_sweep = ["gone", "gone", "locked", None, "locked"]
    remaining_failures = iter(failure_per_sweep)

    async def factory_call(action: str, params: dict[str, Any], origin: str | None = None) -> dict[str, Any]:
        if action == "repos.list":
            return {"repos": ["/repos/deleted"]}
        failure = next(remaining_failures)
        if failure is not None:
            raise FactoryCallError("not_found", failure)
        return {"due": []}

    monkeypatch.setattr(factory_cli, "factory_call", factory_call)

    warning_count_per_sweep = []
    for _ in failure_per_sweep:
        caplog.clear()
        asyncio.run(plan_starts.sweep())
        warning_count_per_sweep.append(len(caplog.records))

    assert warning_count_per_sweep == [1, 0, 1, 0, 1]


@pytest.mark.parametrize("failing_action", [None, "repos.list", "plans.start", "explainers.wake"])
def test_a_round_wakes_the_explainers_once_and_no_failing_call_stops_the_others(
    monkeypatch: pytest.MonkeyPatch, failing_action: str | None
) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []
    answers: dict[str, dict[str, Any]] = {
        "repos.list": {"repos": REPOSITORIES},
        "plans.start": {"due": []},
        "explainers.wake": {"explainers": []},
    }

    async def factory_call(action: str, params: dict[str, Any], origin: str | None = None) -> dict[str, Any]:
        calls.append((action, params))
        if action == failing_action:
            raise FactoryCallError("invalid", f"unknown action {action}")
        return answers[action]

    monkeypatch.setattr(factory_cli, "factory_call", factory_call)

    asyncio.run(plan_starts.sweep_round())

    listed_repositories = [] if failing_action == "repos.list" else REPOSITORIES
    assert [params for action, params in calls if action == "plans.start"] == [
        {"repo": repository} for repository in listed_repositories
    ]
    assert [params for action, params in calls if action == "explainers.wake"] == [{}]


def test_a_failing_wake_is_logged_again_only_after_a_change(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    failure_per_round = ["unknown action", "unknown action", None, "unknown action"]
    remaining_failures = iter(failure_per_round)

    async def factory_call(action: str, params: dict[str, Any], origin: str | None = None) -> dict[str, Any]:
        if action == "repos.list":
            return {"repos": []}
        failure = next(remaining_failures)
        if failure is not None:
            raise FactoryCallError("invalid", failure)
        return {"explainers": []}

    monkeypatch.setattr(factory_cli, "factory_call", factory_call)

    warning_count_per_round = []
    for _ in failure_per_round:
        caplog.clear()
        asyncio.run(plan_starts.sweep_round())
        warning_count_per_round.append(len(caplog.records))

    assert warning_count_per_round == [1, 0, 0, 1]
