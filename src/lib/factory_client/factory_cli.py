"""Runs the agent factory's actions through its command line tool and answers the core's result or its refusal."""

import asyncio
from dataclasses import dataclass
import json
import os
import re
import signal
from typing import Any, Literal, cast

from pydantic import BaseModel, ValidationError

from lib.foundation import perf
from lib.foundation.process_owner import user_program_environment
from lib.foundation.upstream import UpstreamContractError, UpstreamRequestFailed

FACTORY_SOURCE = "https://github.com/patrickab/gigachad-bot/tree/master/packages/agent-factory"

FactoryErrorCode = Literal["invalid", "not_found", "busy", "refused", "failed"]
FACTORY_ERROR_CODES: tuple[FactoryErrorCode, ...] = ("invalid", "not_found", "busy", "refused", "failed")
# `tasks.start` creates a worktree and runs its `after_create` hooks (10 min each) before it answers.
FACTORY_CALL_TIMEOUT_SECONDS = 900.0

STDERR_REFUSAL_LINE = re.compile(r"^factory: ([a-z_]+): (.*)$")


class FactoryCliMissing(RuntimeError):
    """No factory CLI could be started."""


class FactoryCallError(RuntimeError):
    """The factory refused an action or gave no answer.

    `detail` is the core's hint, if any: `{"force": true}` when the parameter `force` would allow a refused removal.
    """

    def __init__(self, code: FactoryErrorCode, message: str, detail: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.detail = detail


async def factory_call(action: str, params: dict[str, Any], origin: str | None = None) -> Any:  # noqa: ANN401 - the core's JSON, as each action shapes it
    """The result of the factory's *action*, None when it answers nothing; *origin* is the Pi session it runs for."""
    if origin == "":
        raise FactoryCallError("invalid", "The origin must be a non-empty session id.")
    session = {} if origin is None else {"PI_SESSION_ID": origin}
    answer = await _answer_from_cli([action, "-", "--call"], stdin=json.dumps(params), extra_env=session)
    if not isinstance(answer, dict):
        raise UpstreamContractError(f"`factory {action} - --call` answered a document that is no object")
    return answer.get("result")


def validated[Answer: BaseModel](model: type[Answer], answer: object) -> Answer:
    """The factory's *answer* as *model*."""
    try:
        return model.model_validate(answer)
    except ValidationError as exc:
        raise UpstreamContractError(f"The factory answered a {model.__name__} of an unknown shape: {exc}") from exc


# Actions that change nothing and that every open page reads again on each factory change.
SHARED_READS = frozenset({"waves.list", "tasks.list", "brainstorm.get", "brainstorm.details"})
_running_reads: dict[str, asyncio.Task[Any]] = {}
_waiting_reads: dict[str, asyncio.Task[Any]] = {}


async def factory_read(action: str, params: dict[str, Any], origin: str | None = None) -> Any:  # noqa: ANN401 - the core's JSON
    """`factory_call` in which equal calls of `SHARED_READS` at one time share a CLI run."""
    if action not in SHARED_READS:
        return await factory_call(action, params, origin=origin)
    key = json.dumps([action, params, origin], sort_keys=True)
    # A run under way may predate the change the caller asks about, so the call joins the run after it.
    read = _waiting_reads.get(key)
    if read is None:
        running = _running_reads.get(key)
        read = asyncio.create_task(_run_read(key, running, action, params, origin))
        (_running_reads if running is None else _waiting_reads)[key] = read
    return await asyncio.shield(read)  # a caller that leaves must not end the run for the others


async def _run_read(
    key: str, previous: asyncio.Task[Any] | None, action: str, params: dict[str, Any], origin: str | None,
) -> Any:  # noqa: ANN401 - the core's JSON
    this_read = cast("asyncio.Task[Any]", asyncio.current_task())
    if previous is not None:
        await asyncio.wait({previous})
        del _waiting_reads[key]
        _running_reads[key] = this_read
    try:
        return await factory_call(action, params, origin=origin)
    finally:
        if _running_reads.get(key) is this_read:
            del _running_reads[key]


async def factory_actions() -> dict[str, Any]:
    """Each action by name: its summary, the JSON schema of its params and whether it changes anything."""
    actions = await _answer_from_cli(["actions", "--json"])
    if not isinstance(actions, dict):
        raise UpstreamContractError("`factory actions --json` answered actions that are no object")
    return actions


@dataclass(frozen=True)
class _CliRun:
    returncode: int  # negative: killed by that signal
    stdout: str
    stderr: str


def _last_line(text: str) -> str:
    lines = text.strip().splitlines()
    return lines[-1] if lines else ""


async def _run_cli(args: list[str], stdin: str | None, extra_env: dict[str, str]) -> _CliRun:
    # Read on every call, so that a promoted factory release needs no restart of the backend.
    command = os.environ.get("AGENT_FACTORY_CLI") or "factory"
    try:
        process = await asyncio.create_subprocess_exec(
            command,
            *args,
            stdin=asyncio.subprocess.DEVNULL if stdin is None else asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=user_program_environment() | extra_env,
        )
    except OSError as exc:
        message = f"The factory is not installed ({command}: {exc}). Install it from {FACTORY_SOURCE}"
        raise FactoryCliMissing(message) from exc
    try:
        stdout, stderr = await asyncio.wait_for(
            process.communicate(None if stdin is None else stdin.encode()), FACTORY_CALL_TIMEOUT_SECONDS
        )
    except TimeoutError as exc:
        # `communicate` could hang here: a wrapper script without `exec` may leave a grandchild holding the pipes open.
        process.kill()
        await process.wait()
        message = f"`{command} {args[0]}` timed out after {FACTORY_CALL_TIMEOUT_SECONDS:g} s and was killed by SIGKILL"
        raise FactoryCallError("failed", message) from exc
    return _CliRun(cast("int", process.returncode), stdout.decode(errors="replace"), stderr.decode(errors="replace"))


def _no_answer(run: _CliRun, cause: str) -> FactoryCallError:
    is_killed = run.returncode < 0
    exit_text = f"was killed by {signal.Signals(-run.returncode).name}" if is_killed else f"exited with {run.returncode}"
    last_stderr_line = _last_line(run.stderr)
    suffix = f": {last_stderr_line}" if last_stderr_line else ""
    return FactoryCallError("failed", f"The factory command {exit_text} {cause}{suffix}")


@dataclass(frozen=True)
class _Refusal:
    code: str
    message: str
    detail: dict[str, Any] | None = None


def _refusal(run: _CliRun) -> _Refusal | None:
    """The refusal printed as JSON on stdout, else as a line on stderr."""
    try:
        document = json.loads(run.stdout)
    except ValueError:
        document = None
    error = document.get("error") if isinstance(document, dict) else None
    if isinstance(error, dict) and isinstance(error.get("code"), str) and isinstance(error.get("message"), str):
        detail = error.get("detail")
        return _Refusal(error["code"], error["message"], detail if isinstance(detail, dict) else None)
    matches = [match for line in run.stderr.splitlines() if (match := STDERR_REFUSAL_LINE.match(line))]
    return _Refusal(code=matches[-1][1], message=matches[-1][2]) if matches else None


async def _answer_from_cli(args: list[str], *, stdin: str | None = None, extra_env: dict[str, str] | None = None) -> Any:  # noqa: ANN401 - the core's JSON
    with perf.measure("child.factory", args[0]):
        run = await _run_cli(args, stdin, extra_env or {})
    if run.returncode < 0:
        raise _no_answer(run, "before it answered")
    if run.returncode != 0:
        refusal = _refusal(run)
        if refusal is None:
            raise _no_answer(run, "without a factory answer")
        if refusal.code not in FACTORY_ERROR_CODES:
            raise UpstreamRequestFailed(500, refusal.message)
        raise FactoryCallError(cast("FactoryErrorCode", refusal.code), refusal.message, refusal.detail)
    try:
        return json.loads(run.stdout)
    except ValueError as exc:
        raise _no_answer(run, "and printed no JSON answer") from exc
