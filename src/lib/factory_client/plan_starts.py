"""Factory work that was left behind (machine off, process died) goes on without any chat or client open: a
background sweep has the factory start missed approved plans and wake its explainers.

- The factory alone decides what is due and starts it: `plans.start` without `plan`, one call per repository, and
  `explainers.wake` without `repo`, one call for all
- A call that fails, also on a factory release that does not know it, is one warning line, repeated only when its
  message changes or after a success; the other calls are still made
- Provides the background job `sweep_forever()`: now and every `SWEEP_SECONDS`, in every backend worker; sweeps
  at once are harmless, as the factory starts a plan only once and repeated wakes do nothing. Never in a preview's
  backend: it would start work on the user's real repositories
"""

import logging

from pydantic import BaseModel

from lib.factory_client import factory_cli
from lib.foundation import background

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
"""The message of each failed last call, by its repository, or by its action when it names none."""


async def sweep() -> None:
    """Have the factory start the due plans of every registered repository."""
    answer = RegisteredRepositories.model_validate(await factory_cli.factory_call("repos.list", {}))
    for repository in answer.repos:
        try:
            await _start_due_plans(repository)
        except Exception as exc:
            _report_failure(repository, f"The due plans of {repository} could not be started", exc)
        else:
            _last_failures.pop(repository, None)


def _report_failure(call: str, summary: str, exc: Exception) -> None:
    """Log the failure unless the call last failed the same way: a deleted repository fails on every sweep."""
    message = _in_one_line(exc)
    if _last_failures.get(call) == message:
        return
    _last_failures[call] = message
    log.warning("%s: %s", summary, message)


async def _start_due_plans(repository: str) -> None:
    answer = DuePlans.model_validate(await factory_cli.factory_call("plans.start", {"repo": repository}))
    for plan in answer.due:
        if plan.error is None:
            log.info("Started the due plan %s of %s, declared: %s", plan.plan, repository, plan.declared)
        else:
            log.warning("The due plan %s of %s did not start: %s", plan.plan, repository, plan.error)


def _in_one_line(exc: Exception) -> str:
    return " ".join(str(exc).split())


async def _sweep_if_listed() -> None:
    """Sweep; repositories that cannot be listed are one warning line without a traceback."""
    try:
        await sweep()
    except Exception as exc:
        log.warning("The factory's repositories could not be listed: %s", _in_one_line(exc))


async def _wake_explainers() -> None:
    """Have the factory go on explaining findings and cleaning up, in every repository it was woken for before."""
    try:
        await factory_cli.factory_call("explainers.wake", {})
    except Exception as exc:
        _report_failure("explainers.wake", "The factory's explainers could not be woken", exc)
    else:
        _last_failures.pop("explainers.wake", None)


async def sweep_round() -> None:
    """One round of the background job."""
    await _sweep_if_listed()
    await _wake_explainers()


async def sweep_forever() -> None:
    await background.repeat(sweep_round, SWEEP_SECONDS, "The sweep for missed factory work failed")
