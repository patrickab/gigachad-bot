"""Background job that has the factory start missed approved plans and wake its explainers, without any client open."""

import logging

from pydantic import BaseModel

from lib.factory_client import factory_cli
from lib.foundation import background

log = logging.getLogger(__name__)

SWEEP_SECONDS = 300


class RegisteredRepositories(BaseModel):
    """The factory's `repos.list` answer: the paths of the main checkouts."""

    repos: list[str]


class DuePlan(BaseModel):
    plan: str
    declared: list[str]
    error: str | None  # None when it started


class DuePlans(BaseModel):
    """The factory's `plans.start` answer when no plan is named."""

    due: list[DuePlan]


# By repository, or by action when the call names none.
_last_failures: dict[str, str] = {}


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
    # A deleted repository fails the same way on every sweep: say it once.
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
    try:
        await sweep()
    except Exception as exc:
        log.warning("The factory's repositories could not be listed: %s", _in_one_line(exc))


async def _wake_explainers() -> None:
    """Have the factory go on explaining findings and cleaning up."""
    try:
        await factory_cli.factory_call("explainers.wake", {})
    except Exception as exc:
        _report_failure("explainers.wake", "The factory's explainers could not be woken", exc)
    else:
        _last_failures.pop("explainers.wake", None)


async def sweep_round() -> None:
    await _sweep_if_listed()
    await _wake_explainers()


async def sweep_forever() -> None:
    await background.repeat(sweep_round, SWEEP_SECONDS, "The sweep for missed factory work failed")
