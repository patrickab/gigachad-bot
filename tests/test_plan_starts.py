"""The plan start sweep asks the factory for the due plans of every registered repository; the factory call is fake."""

import asyncio
from collections.abc import Callable
from typing import Any

import pytest

from lib import factory_cli, plan_starts
from lib.factory_cli import FactoryCallError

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
