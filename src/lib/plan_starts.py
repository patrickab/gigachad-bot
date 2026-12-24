"""Approved plans whose start was missed (machine off, process died) start without any chat or client open: a
background sweep asks the factory for the due plans of every registered repository.

- The factory alone decides what is due and starts it: `plans.start` without `plan`, one call per repository
- A repository whose call fails, also on a factory release that refuses `plans.start` without `plan`, is one warning
  line, repeated only when its message changes or after a success; the others are still asked
- Provides `start()`/`stop()` for the backend lifespan: both now and every `SWEEP_SECONDS`, in every backend worker;
  sweeps at once are harmless, as the factory starts a plan only once. Never in a preview's backend: it would start
  plans of the user's real repositories
"""

import asyncio
import logging

from pydantic import BaseModel

from lib import factory_cli

log = logging.getLogger(__name__)

SWEEP_SECONDS = 300


class RegisteredRepositories(BaseModel):
    """The factory's `repos.list` answer: primary checkout paths."""

    repos: list[str]


class DuePlan(BaseModel):
    """A plan the factory found due; `error` says why its start failed, None when it started."""

    plan: str
    declared: list[str]
    error: str | None


class DuePlans(BaseModel):
    """The factory's `plans.start` answer when no plan is named."""

    due: list[DuePlan]


_last_failures: dict[str, str] = {}
"""The message of each repository whose last call failed."""


async def sweep() -> None:
    """Have the factory start the due plans of every registered repository."""
    answer = RegisteredRepositories.model_validate(await factory_cli.factory_call("repos.list", {}))
    for repository in answer.repos:
        try:
            await _start_due_plans(repository)
        except Exception as exc:
            _report_failure(repository, _in_one_line(exc))
        else:
            _last_failures.pop(repository, None)


def _report_failure(repository: str, message: str) -> None:
    """Log the failure unless the last sweep failed the same way: a deleted repository fails on every one."""
    if _last_failures.get(repository) == message:
        return
    _last_failures[repository] = message
    log.warning("The due plans of %s could not be started: %s", repository, message)


async def _start_due_plans(repository: str) -> None:
    answer = DuePlans.model_validate(await factory_cli.factory_call("plans.start", {"repo": repository}))
    for plan in answer.due:
        if plan.error is None:
            log.info("Started the due plan %s of %s, declared: %s", plan.plan, repository, plan.declared)
        else:
            log.warning("The due plan %s of %s did not start: %s", plan.plan, repository, plan.error)


def _in_one_line(exc: Exception) -> str:
    return " ".join(str(exc).split())


async def _sweep_forever() -> None:
    while True:
        try:
            await sweep()
        except Exception as exc:
            log.warning("The factory's repositories could not be listed: %s", _in_one_line(exc))
        await asyncio.sleep(SWEEP_SECONDS)


_tasks: list[asyncio.Task[None]] = []


def start() -> None:
    """Sweep now and every `SWEEP_SECONDS` in the background, for the backend's lifetime."""
    _tasks.append(asyncio.create_task(_sweep_forever(), name="plan-starts"))


async def stop() -> None:
    for task in _tasks:
        task.cancel()
    await asyncio.gather(*_tasks, return_exceptions=True)
    _tasks.clear()
