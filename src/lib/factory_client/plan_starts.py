"""Background job that has the factory start missed approved plans and wake its explainers, without any client open.

One process of the host sweeps at a time; another takes over within seconds after it ends.
"""

import logging

from lib.factory_client import factory_cli
from lib.factory_client.generated_models import DuePlans, RegisteredRepositories
from lib.foundation import background, file_lock

log = logging.getLogger(__name__)

SWEEP_SECONDS = 300
TAKEOVER_POLL_SECONDS = 1


# A deleted repository fails the same way on every sweep: say it once.
_plan_failures = background.FailureLog(log, "The due plans of %s could not be started: %s")
_wake_failures = background.FailureLog(log, "The factory's explainers could not be woken by %s: %s")


async def sweep() -> None:
    """Have the factory start the due plans of every registered repository that can have one."""
    answer = factory_cli.validated(RegisteredRepositories, await factory_cli.factory_call("repos.list", {}))
    # An older factory release does not say which repositories have a brainstorm, and so may have plans.
    repositories = answer.repos if answer.with_brainstorm is None else answer.with_brainstorm
    for repository in repositories:
        try:
            await _start_due_plans(repository)
        except Exception as exc:
            _plan_failures.failed(repository, _in_one_line(exc))
        else:
            _plan_failures.succeeded(repository)


async def _start_due_plans(repository: str) -> None:
    answer = factory_cli.validated(DuePlans, await factory_cli.factory_call("plans.start", {"repo": repository}))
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
        _wake_failures.failed("explainers.wake", _in_one_line(exc))
    else:
        _wake_failures.succeeded("explainers.wake")


async def sweep_round() -> None:
    await _sweep_if_listed()
    await _wake_explainers()


async def sweep_forever() -> None:
    """Sweep round after round, as soon as no other process of the host does."""
    async with file_lock.async_file_lock("factory-sweep", poll_seconds=TAKEOVER_POLL_SECONDS):
        await background.repeat(sweep_round, SWEEP_SECONDS, "The sweep for missed factory work failed")
