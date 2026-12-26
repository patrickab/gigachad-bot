"""Runs the programs of `src/heavy_jobs/` (PDF parsing, deep research) as processes in the environment made for them.

- The program comes from this checkout, the environment from this checkout when it has one, else from the main checkout:
  worktrees of tasks, sessions and previews never get one
- A task or review preview runs in an export without `.git`: `lib.previews.preview_runtime` names the main checkout in
  `MAIN_CHECKOUT_VARIABLE`, which counts when git names none
- A missing or outdated environment raises `HeavyJobsEnvironmentError` with the install command, nothing installs it here
- Every job leads a process group of its own, killed when the job ends, its caller is cancelled or `cancel_jobs` runs. What
  leaves the group still carries the owner mark of `process_owner`
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from pathlib import Path
import signal
import subprocess
import threading
from typing import TYPE_CHECKING

from config import is_production
from lib.foundation.git import remembered_main_checkout
from lib.foundation.process_owner import owned_environment

if TYPE_CHECKING:
    from collections.abc import Mapping

log = logging.getLogger(__name__)

CHECKOUT = Path(__file__).resolve().parents[3]
PROJECT = "src/heavy_jobs"
INSTALL_COMMAND = f"uv sync --locked --project {PROJECT}"
MAIN_CHECKOUT_VARIABLE = "GIGACHAD_MAIN_CHECKOUT"
_OUTPUT_TAIL_LENGTH = 2000
# The check of an environment takes milliseconds, unless an install holds it.
_INSTALL_RUNNING_AFTER_SECONDS = 2

# Process groups of the running jobs, by their leader's pid.
_active_jobs: set[int] = set()
_active_jobs_lock = threading.Lock()
_cancel_event = threading.Event()


class HeavyJobsEnvironmentError(RuntimeError):
    """The environment of the heavy jobs is missing or outdated, the message says how to install it."""


class HeavyJobFailedError(RuntimeError):
    """A program failed or left no result, the message ends with the end of its *output*."""

    def __init__(self, program: str, status: int | None, output: str) -> None:
        super().__init__(f"{program} failed with status {status}: {output[-_OUTPUT_TAIL_LENGTH:]}")
        self.output = output


def _kill(group: int) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(group, signal.SIGKILL)


def cancel_jobs() -> None:
    """Stop every running job and refuse new ones until `reset_cancel`."""
    _cancel_event.set()
    with _active_jobs_lock:
        for group in _active_jobs:
            _kill(group)


def reset_cancel() -> None:
    _cancel_event.clear()


def should_cancel() -> bool:
    """True once shutdown has requested cancellation of running jobs."""
    return _cancel_event.is_set()


def _raise_when_cancelled(program: str) -> None:
    if should_cancel():
        raise RuntimeError(f"{program} cancelled: the backend stops")


def _is_current(environment: Path, timeout_seconds: float | None) -> bool:
    """Whether *environment* holds what this checkout's lockfile names. Waits for an install that is under way."""
    check = subprocess.run(
        ["uv", "sync", "--frozen", "--check", "--project", PROJECT],
        cwd=CHECKOUT,
        env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(environment)},
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout_seconds,
    )
    if check.returncode:
        log.warning("The heavy jobs' environment %s is not current: %s", environment, check.stderr[-_OUTPUT_TAIL_LENGTH:])
    return check.returncode == 0


def _main_checkout() -> Path | None:
    named_checkout = os.environ.get(MAIN_CHECKOUT_VARIABLE)
    return remembered_main_checkout(CHECKOUT) or (Path(named_checkout) if named_checkout else None)


def heavy_jobs_python(check_timeout_seconds: float | None = None) -> Path:
    """The Python of the environment the heavy jobs run in, raises `HeavyJobsEnvironmentError` without a current one."""
    has_own_environment = (CHECKOUT / PROJECT / ".venv").exists()
    environment_checkout = CHECKOUT if has_own_environment else _main_checkout() or CHECKOUT
    environment = environment_checkout / PROJECT / ".venv"

    if environment.exists() and _is_current(environment, check_timeout_seconds):
        return environment / "bin" / "python"

    # Production is a linked worktree with an environment of its own.
    install_folder = CHECKOUT if is_production() else environment_checkout
    problem = "outdated" if environment.exists() else "missing"
    raise HeavyJobsEnvironmentError(
        f"The environment of PDF parsing and deep research is {problem}. Run in {install_folder}: {INSTALL_COMMAND}"
    )


def environment_error() -> HeavyJobsEnvironmentError | None:
    """What keeps a job from starting now. None also while an install is under way: a job started now waits for it."""
    try:
        heavy_jobs_python(check_timeout_seconds=_INSTALL_RUNNING_AFTER_SECONDS)
    except HeavyJobsEnvironmentError as error:
        return error
    except subprocess.TimeoutExpired:
        return None
    return None


async def run_heavy_job(
    program: str,
    *arguments: str,
    result: Path,
    standard_input: str = "",
    variables: Mapping[str, str] | None = None,
    timeout_seconds: float | None = None,
) -> None:
    """Run *program* of `src/heavy_jobs/`, which writes the file *result*; raises `HeavyJobFailedError` when it does not.

    *variables* reach this process alone, on top of the backend's environment.
    """
    _raise_when_cancelled(program)
    python = await asyncio.to_thread(heavy_jobs_python)
    # Unbuffered: the output of a failed program then ends with its error.
    environment = {**os.environ, "PYTHONUNBUFFERED": "1", **(variables or {})}
    process = await asyncio.create_subprocess_exec(
        str(python),
        str(CHECKOUT / PROJECT / program),
        *arguments,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        env=owned_environment(environment),
        start_new_session=True,
    )
    with _active_jobs_lock:
        _active_jobs.add(process.pid)
        if should_cancel():  # shutdown came while the process started
            _kill(process.pid)
    try:
        async with asyncio.timeout(timeout_seconds):
            output, _ = await process.communicate(standard_input.encode())
    finally:
        with _active_jobs_lock:
            _active_jobs.discard(process.pid)
            _kill(process.pid)
    _raise_when_cancelled(program)
    if process.returncode or not result.is_file():
        raise HeavyJobFailedError(program, process.returncode, output.decode(errors="replace"))
