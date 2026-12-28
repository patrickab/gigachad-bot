"""Run throwaway Python scripts in the native sandbox (`agent-sandbox`) from asyncio."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Protocol

from agent_sandbox import AgentSandboxError, Sandbox

_MAX_PARALLEL_SCRIPTS = 16


class SandboxScriptError(RuntimeError):
    """A script failed; the message says why."""


class SandboxRunner(Protocol):
    async def run_script(self, script: str, *, profile: str, interpreter: str, timeout: float) -> str: ...


class AgentSandboxRunnerAdapter:
    """Runs scripts side by side, those beyond `_MAX_PARALLEL_SCRIPTS` once an earlier one ends."""

    def __init__(self, sandbox: Sandbox | None = None) -> None:
        self._sandbox = sandbox or Sandbox()
        # A script holds its thread until it ends: in the default executor it would keep short calls waiting
        self._executor = ThreadPoolExecutor(_MAX_PARALLEL_SCRIPTS, thread_name_prefix="sandbox-script")

    async def run_script(self, script: str, *, profile: str, interpreter: str, timeout: float) -> str:
        """The script's output; raises `SandboxScriptError` when it fails."""
        run = partial(self._sandbox.run_python_script, interpreter, script, timeout, profile_name=profile)
        try:
            return await asyncio.get_running_loop().run_in_executor(self._executor, run)
        except AgentSandboxError as exc:
            raise SandboxScriptError(str(exc)) from exc
