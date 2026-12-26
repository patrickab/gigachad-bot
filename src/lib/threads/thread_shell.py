"""The Pi tab's `!` and `!!` on agent threads: a shell command run by gigachad, not by the harness (contract pi-tab-threads).

- `run_shell` runs `bash -lc <command>` in the thread's folder as the host user, stdout and stderr merged, with Pi's
  `!` output cap (the last 2000 lines and 50 KB); the backend's own credentials stay out of its environment
  (`lib.foundation.process_owner.user_program_environment`: the command has what Pi has)
- A run ends when its shell exits. What the command left in the background goes on, and its output is read and dropped as
  long as the backend runs: a closed pipe would end it at its next write
- Pi's `!` had no timeout, but an HTTP request cannot wait forever: after `SHELL_TIMEOUT_SECONDS` the command's whole
  process group is killed and its exit code is None; a cancelled request kills it too
- In a reading session (contract reading-session) the command sees the folder as a read-only mount, as the agent's turns do;
  without a working `bwrap` it does not run
- A run becomes a UI-only part (`lib.threads.thread_ui_parts`, tool `shell`); `!` marks it `contextPending`, and
  `lib.threads.thread_sends` prepends the pending parts to the thread's next send (`with_context`)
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

from lib.foundation.process_owner import user_program_environment
from lib.threads.thread_ui_parts import PENDING_CONTEXT_KEY, WIDGET_ERROR_TOOL, UiPart

if TYPE_CHECKING:
    from pathlib import Path

SHELL_TOOL = "shell"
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
    """The last bytes of a pipe, bounded while the event loop reads it to its end."""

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
        """The kept tail as Pi's `!` shows it, and whether anything was left out."""
        is_byte_cut = self.is_cut or len(self.data) > MAX_OUTPUT_BYTES
        lines = bytes(self.data[-MAX_OUTPUT_BYTES:]).decode(errors="replace").split("\n")
        if is_byte_cut:
            lines = lines[1:]  # its first line was cut mid-way
        is_line_cut = len(lines) > MAX_OUTPUT_LINES
        return "\n".join(lines[-MAX_OUTPUT_LINES:]), is_byte_cut or is_line_cut


def _read_only_mount(folder: Path) -> list[str]:
    """The command line that runs what follows it with *folder* read-only and every other path as it is."""
    if shutil.which("bwrap") is None:
        raise FileNotFoundError("bubblewrap (`bwrap`) is not installed, so the command cannot run read-only")
    mounted = str(folder.resolve())
    return ["bwrap", "--die-with-parent", "--dev-bind", "/", "/", "--ro-bind", mounted, mounted, "--chdir", str(folder), "--"]


async def run_shell(command: str, cwd: Path, *, is_read_only: bool = False) -> ShellRun:
    """Run *command* in *cwd*; `OSError` when the folder is gone or bash, or bubblewrap for a read-only run, cannot start."""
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
    """Start *command* with its output going to *tail*.

    The pipe is our own: with `asyncio.subprocess.PIPE`, `Process.wait` waits for the pipe's end instead of the shell's.
    """
    mount = _read_only_mount(cwd) if is_read_only else []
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
            env=user_program_environment(),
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
    """The UI-only part recording *run*; a context run waits for the thread's next send."""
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
    """*text* after the pending parts: `!` runs as Pi gives them to the model, and script errors of widgets."""
    blocks = [_context_block(part) for part in parts]
    return "\n\n".join([*blocks, text])


def may_hold_context(message: str) -> bool:
    """Whether *message* may hold a block of `with_context`: a cheap check before `split_context` compares the stored parts."""
    return _SHELL_BLOCK_START in message or _WIDGET_ERROR_BLOCK_START in message


def split_context(told_parts: list[UiPart], message: str) -> tuple[list[UiPart], str]:
    """The parts `with_context` put before the text of *message*, and the text; compared whole, for an output can hold any text."""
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
