"""Shell commands the user runs in an agent thread with `!` or `!!`; the output of `!` goes to the agent with the next message.

A command gets only the environment variables that the agent's own shell commands get.
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
import os
import shutil
import signal
from typing import TYPE_CHECKING, override
from uuid import uuid4

from lib.foundation.process_owner import handed_on_environment
from lib.threads.thread_ui_parts import PENDING_CONTEXT_KEY, WIDGET_ERROR_TOOL, UiPart

if TYPE_CHECKING:
    from pathlib import Path

SHELL_TOOL = "shell"
# The limits of Pi's own `!`.
MAX_OUTPUT_LINES = 2000
MAX_OUTPUT_BYTES = 50 * 1024
SHELL_TIMEOUT_SECONDS = 600.0
OUTPUT_GRACE_SECONDS = 0.5
_SHELL_BLOCK_START = "Ran `"
_WIDGET_ERROR_BLOCK_START = "Script error in widget "


@dataclass(frozen=True)
class ShellRun:
    """A finished command: `exit_code` is None when it was killed for its timeout."""

    output: str
    exit_code: int | None
    is_truncated: bool


@dataclass
class _OutputTail(asyncio.Protocol):
    """The last bytes of a pipe.

    It is read to its end, also after the run: a closed pipe would kill what the command left in the background.
    """

    data: bytearray = field(default_factory=bytearray)
    is_cut: bool = False
    is_closed: asyncio.Event = field(default_factory=asyncio.Event)

    @override
    def connection_lost(self, exc: Exception | None) -> None:
        self.is_closed.set()

    async def wait_for_rest(self) -> None:
        """Wait for the pipe's end, only briefly: a background process may hold it open."""
        with suppress(TimeoutError):
            await asyncio.wait_for(self.is_closed.wait(), OUTPUT_GRACE_SECONDS)

    @override
    def data_received(self, data: bytes) -> None:
        self.data += data
        if len(self.data) > 2 * MAX_OUTPUT_BYTES:
            del self.data[: len(self.data) - MAX_OUTPUT_BYTES]
            self.is_cut = True

    def text(self) -> tuple[str, bool]:
        """The last whole lines, and whether anything was left out."""
        is_byte_cut = self.is_cut or len(self.data) > MAX_OUTPUT_BYTES
        lines = bytes(self.data[-MAX_OUTPUT_BYTES:]).decode(errors="replace").split("\n")
        if is_byte_cut:
            lines = lines[1:]  # its first line was cut mid-way
        is_line_cut = len(lines) > MAX_OUTPUT_LINES
        return "\n".join(lines[-MAX_OUTPUT_LINES:]), is_byte_cut or is_line_cut


def _read_only_mount(folder: Path) -> list[str]:
    """The start of a command line that runs the rest with *folder* read-only and every other path as it is."""
    if shutil.which("bwrap") is None:
        raise FileNotFoundError("bubblewrap (`bwrap`) is not installed, so the command cannot run read-only")
    mounted = str(folder.resolve())
    return ["bwrap", "--die-with-parent", "--dev-bind", "/", "/", "--ro-bind", mounted, mounted, "--chdir", str(folder), "--"]


async def run_shell(command: str, cwd: Path, *, is_read_only: bool = False) -> ShellRun:
    """Run *command* in *cwd* until its shell exits, killed after `SHELL_TIMEOUT_SECONDS`; `OSError` when it cannot start.

    What the command started in the background goes on.
    """
    tail = _OutputTail()
    process = await _start_shell(command, cwd, tail, is_read_only)
    is_timed_out = False
    try:
        await asyncio.wait_for(process.wait(), SHELL_TIMEOUT_SECONDS)
        await tail.wait_for_rest()
    except TimeoutError:
        is_timed_out = True
        await _kill_group(process, tail)
        tail.data_received(f"\n[killed after {SHELL_TIMEOUT_SECONDS:g} s]".encode())
    except asyncio.CancelledError:
        await _kill_group(process, tail)
        raise
    output, is_truncated = tail.text()
    return ShellRun(output, None if is_timed_out else process.returncode, is_truncated)


async def _start_shell(command: str, cwd: Path, tail: _OutputTail, is_read_only: bool) -> asyncio.subprocess.Process:
    mount = _read_only_mount(cwd) if is_read_only else []
    # Not `asyncio.subprocess.PIPE`: with it `Process.wait` waits for the pipe's end instead of the shell's.
    read_end, write_end = os.pipe()
    try:
        output = open(read_end, "rb", buffering=0)  # noqa: SIM115 -- the event loop closes it at the pipe's end
        await asyncio.get_running_loop().connect_read_pipe(lambda: tail, output)
        return await asyncio.create_subprocess_exec(
            *mount,
            "bash",
            "-lc",
            command,
            cwd=cwd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=write_end,
            stderr=asyncio.subprocess.STDOUT,
            env=handed_on_environment(),
            start_new_session=True,
        )
    finally:
        os.close(write_end)


async def _kill_group(process: asyncio.subprocess.Process, tail: _OutputTail) -> None:
    """End the shell and all it started, also when the shell itself has already exited."""
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    await process.wait()
    await tail.wait_for_rest()


def shell_part(command: str, run: ShellRun, is_context: bool) -> UiPart:
    """The part that records *run*; with *is_context* it goes to the agent with the next message."""
    content = {
        "command": command,
        "output": run.output,
        "exitCode": run.exit_code,
        "truncated": run.is_truncated,
        "context": is_context,
        PENDING_CONTEXT_KEY: is_context,
    }
    return UiPart(call_id=str(uuid4()), tool=SHELL_TOOL, at=datetime.now(UTC), content=content)


def with_context(parts: list[UiPart], text: str) -> str:
    """The message to the agent: *parts*, then *text*."""
    blocks = [_context_block(part) for part in parts]
    return "\n\n".join([*blocks, text])


def may_hold_context(message: str) -> bool:
    """False when `split_context` would find no part in *message*, whichever parts were told."""
    return _SHELL_BLOCK_START in message or _WIDGET_ERROR_BLOCK_START in message


def split_context(told_parts: list[UiPart], message: str) -> tuple[list[UiPart], str]:
    """The parts `with_context` put before the text of *message*, and the text."""
    # Compared whole: an output can hold any text, a block's end too.
    blocks = [(part, f"{_context_block(part)}\n\n") for part in told_parts]
    found: list[UiPart] = []
    while match := next((entry for entry in blocks if message.startswith(entry[1])), None):
        blocks.remove(match)
        found.append(match[0])
        message = message.removeprefix(match[1])
    return found, message


def _context_block(part: UiPart) -> str:
    if not isinstance(part.content, dict):
        raise TypeError(f"A pending-context part holds an object, got {part.content!r} ({part.tool})")
    if part.tool == WIDGET_ERROR_TOOL:
        widget, title, message = (part.content[key] for key in ("widget", "title", "message"))
        return f'{_WIDGET_ERROR_BLOCK_START}{widget} ("{title}"):\n```\n{message}\n```'
    return f"{_SHELL_BLOCK_START}{part.content['command']}`\n```\n{part.content['output']}\n```"
