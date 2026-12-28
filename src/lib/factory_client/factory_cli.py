"""The factory core's actions, run by the agent-factory package's `factory` CLI once per call (contract factory-call-route).

- Consumes the CLI: `factory <action> - --call` with the params as JSON on stdin, answering one JSON document with
  `result` (left out when the action answers nothing) or `error`; `factory actions --json` for the catalogue. Only
  `--call` gives a refusal's `detail`: `--json` drops it. The command is resolved anew per call (env
  `AGENT_FACTORY_CLI`, else `factory` on PATH), so a factory promotion reaches the next call without a backend restart
- Provides `factory_call`/`factory_actions` to `routes/factory.py` (and through it the preview and decision routes) and
  `lib.threads.decision_asks`:
  the core's result untouched, a refusal `FactoryCallError` with the core's code, no startable CLI `FactoryPluginMissing`
- Provides `validated`: a result as its model, an answer of another shape `UpstreamContractError`
- Provides `factory_read`: `factory_call` for `SHARED_READS`, where equal calls at one time share a CLI run, so more tabs and
  devices cost the host no more processes
- The calling Pi session is never a param: a string `origin` runs that one CLI process with `PI_SESSION_ID=<origin>`
- A refusal is read from the stdout document `{"error": {code, message, detail?}}`, else from the stderr line
  `factory: <code>: <message>`; a code is never invented. A run without either is `FactoryCallError("failed")` naming
  its exit and stderr's last line; a code the backend does not know stays the CLI's, as a 500 `UpstreamRequestFailed`
- The CLI gets `lib.foundation.process_owner.user_program_environment`: a runner an action starts inherits it in turn, as one started
  from a terminal inherits the shell's (user decision: a factory task has everything Pi has). A timeout kills the CLI
  process only
- A backend restart loses a call in flight: the unit's stop kills the CLI with the backend, a dev reload orphans it to
  finish unanswered. A runner already started lives on in its own systemd scope
- Each CLI run is recorded as `child.factory` under its action alone, never with its params (contract perf-records)
- Keeps no factory state and imports no factory module
"""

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

# Where the factory's CLI and Pi extension come from: a package of this repo with releases of its own.
FACTORY_PLUGIN_SOURCE = "https://github.com/patrickab/gigachad-bot/tree/master/packages/agent-factory"

FactoryErrorCode = Literal["invalid", "not_found", "busy", "refused", "failed"]
FACTORY_ERROR_CODES: tuple[FactoryErrorCode, ...] = ("invalid", "not_found", "busy", "refused", "failed")
# `tasks.start` creates a worktree and runs its `after_create` hooks (10 min each in the plugin) before it answers.
FACTORY_CALL_TIMEOUT_SECONDS = 900.0

# The refusal line the CLI writes to stderr.
STDERR_REFUSAL_LINE = re.compile(r"^factory: ([a-z_]+): (.*)$")


class FactoryPluginMissing(RuntimeError):
    """No factory CLI could be started: the message names the command and where the factory comes from."""


class FactoryCallError(RuntimeError):
    """The factory core refused an action: `code` is the core's (`FACTORY_ERROR_CODES`), the message one sentence,
    `detail` the core's structured hint when it gives one (`{"force": true}`: `force` would allow the refused removal)."""

    def __init__(self, code: FactoryErrorCode, message: str, detail: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.detail = detail


async def factory_call(action: str, params: dict[str, Any], origin: str | None = None) -> Any:  # noqa: ANN401 - the core's JSON, as each action shapes it
    """Run the factory core's *action* with *params*, as the Pi session *origin* when given; its result, None without one."""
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


# What every open page reads again on each factory change. They change nothing, so one answer serves equal calls.
SHARED_READS = frozenset({"waves.list", "tasks.list", "brainstorm.get", "brainstorm.details"})
_running_reads: dict[str, asyncio.Task[Any]] = {}
_waiting_reads: dict[str, asyncio.Task[Any]] = {}


async def factory_read(action: str, params: dict[str, Any], origin: str | None = None) -> Any:  # noqa: ANN401 - the core's JSON
    """`factory_call`, sharing the CLI run of equal `SHARED_READS`: at most one runs and one waits per action, params, origin.

    A call during a run never takes that run's answer, which may predate the change the caller asks about: it joins
    the one run that starts after it."""
    if action not in SHARED_READS:
        return await factory_call(action, params, origin=origin)
    key = json.dumps([action, params, origin], sort_keys=True)
    read = _waiting_reads.get(key)
    if read is None:
        running = _running_reads.get(key)
        read = asyncio.create_task(_run_read(key, running, action, params, origin))
        (_running_reads if running is None else _waiting_reads)[key] = read
    return await asyncio.shield(read)  # A caller that leaves must not end the run for the others


async def _run_read(
    key: str, previous: asyncio.Task[Any] | None, action: str, params: dict[str, Any], origin: str | None,
) -> Any:  # noqa: ANN401 - the core's JSON
    """The CLI run of one shared read, after *previous* ended however it did."""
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
    """The factory core's `ACTIONS`: each action's summary, JSON schema of its params and whether it changes anything."""
    actions = await _answer_from_cli(["actions", "--json"])
    if not isinstance(actions, dict):
        raise UpstreamContractError("`factory actions --json` answered actions that are no object")
    return actions


@dataclass(frozen=True)
class _CliRun:
    """One finished CLI run: its return code (negative: killed by that signal), stdout and stderr."""

    returncode: int
    stdout: str
    stderr: str


def _last_line(text: str) -> str:
    lines = text.strip().splitlines()
    return lines[-1] if lines else ""


async def _run_cli(args: list[str], stdin: str | None, extra_env: dict[str, str]) -> _CliRun:
    """Run the factory command; `FactoryPluginMissing` when it cannot be started, `FactoryCallError` on the timeout."""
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
        message = f"The factory is not installed ({command}: {exc}). Install it from {FACTORY_PLUGIN_SOURCE}"
        raise FactoryPluginMissing(message) from exc
    try:
        stdout, stderr = await asyncio.wait_for(
            process.communicate(None if stdin is None else stdin.encode()), FACTORY_CALL_TIMEOUT_SECONDS
        )
    except TimeoutError as exc:
        # Kill and reap the CLI only: a wrapper script without `exec` may leave a grandchild holding the pipes open.
        process.kill()
        await process.wait()
        message = f"`{command} {args[0]}` timed out after {FACTORY_CALL_TIMEOUT_SECONDS:g} s and was killed by SIGKILL"
        raise FactoryCallError("failed", message) from exc
    return _CliRun(cast("int", process.returncode), stdout.decode(errors="replace"), stderr.decode(errors="replace"))


def _no_answer(run: _CliRun, cause: str) -> FactoryCallError:
    """`failed` for a run that gave no factory answer, naming its exit and stderr's last line."""
    is_killed = run.returncode < 0
    exit_text = f"was killed by {signal.Signals(-run.returncode).name}" if is_killed else f"exited with {run.returncode}"
    last_stderr_line = _last_line(run.stderr)
    suffix = f": {last_stderr_line}" if last_stderr_line else ""
    return FactoryCallError("failed", f"The factory command {exit_text} {cause}{suffix}")


def _refusal(run: _CliRun) -> tuple[str, str, dict[str, Any] | None] | None:
    """`(code, message, detail)` of the stdout document's `error`, else of stderr's last refusal line; None if none."""
    try:
        document = json.loads(run.stdout)
    except ValueError:
        document = None
    error = document.get("error") if isinstance(document, dict) else None
    if isinstance(error, dict) and isinstance(error.get("code"), str) and isinstance(error.get("message"), str):
        detail = error.get("detail")
        return error["code"], error["message"], detail if isinstance(detail, dict) else None
    matches = [match for line in run.stderr.splitlines() if (match := STDERR_REFUSAL_LINE.match(line))]
    return (matches[-1][1], matches[-1][2], None) if matches else None


async def _answer_from_cli(args: list[str], *, stdin: str | None = None, extra_env: dict[str, str] | None = None) -> Any:  # noqa: ANN401 - the core's JSON
    """The one JSON document the CLI printed, or its refusal or failure raised."""
    with perf.measure("child.factory", args[0]):
        run = await _run_cli(args, stdin, extra_env or {})
    if run.returncode < 0:
        raise _no_answer(run, "before it answered")
    if run.returncode != 0:
        refusal = _refusal(run)
        if refusal is None:
            raise _no_answer(run, "without a factory answer")
        code, message, detail = refusal
        if code not in FACTORY_ERROR_CODES:
            raise UpstreamRequestFailed(500, message)
        raise FactoryCallError(cast("FactoryErrorCode", code), message, detail)
    try:
        return json.loads(run.stdout)
    except ValueError as exc:
        raise _no_answer(run, "and printed no JSON answer") from exc
