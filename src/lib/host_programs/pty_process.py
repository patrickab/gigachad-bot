"""A child process on a pseudo-terminal: bytes in and out, resizes, and a hangup on close.

- Output nobody takes is bounded: from `_PAUSE_READING_BYTES` on the terminal is not read, so the kernel holds the program back
- Output is handed over in large chunks: the kernel returns a fast program's in pieces of some 30 bytes, one frame each
  floods a browser
- The terminal is non-blocking: input it has no room for waits here, in order and unbounded, until the program reads,
  dropped once no program holds the terminal
- Used by `backend.routes.terminal` (shells) and `lib.host_programs.neovim_session`
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import os
import select
import signal
import struct
import subprocess
import termios
from typing import TYPE_CHECKING

from lib.foundation.process_owner import user_program_environment

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

_READ_BYTES_PER_TURN = 4096
_PAUSE_READING_BYTES = 256 * 1024
_SHUTDOWN_SECONDS = 2


def set_terminal_size(fd: int, rows: int, cols: int) -> None:
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))


def claim_controlling_terminal() -> None:
    """Make the PTY the child's controlling terminal so resizes deliver SIGWINCH."""
    fcntl.ioctl(0, termios.TIOCSCTTY, 0)


def is_hung_up(terminal_fd: int) -> bool:
    """No program holds the terminal any more; output it left may still wait."""
    poller = select.poll()
    poller.register(terminal_fd, 0)  # a hangup is reported unasked
    return any(events & select.POLLHUP for _, events in poller.poll(0))


def terminal_environment() -> dict[str, str]:
    """The environment of a user's terminal program, true color on."""
    environment = {**user_program_environment(), "TERM": "xterm-256color", "COLORTERM": "truecolor"}
    environment.pop("NVIM", None)  # set when the backend itself runs inside a Neovim terminal
    return environment


class PtyProcess:
    """One process in its own session on a PTY.

    Examples
    --------
    >>> shell = PtyProcess.spawn(["bash", "-l"], cwd=Path.home(), rows=40, cols=120)
    >>> shell.write_input(b"ls\\r")
    >>> while (output := await shell.read_output()) is not None: ...
    >>> await shell.close()
    """

    def __init__(self, process: subprocess.Popen, terminal_fd: int) -> None:
        self._process = process
        self._terminal_fd = terminal_fd
        self._waiting_output = bytearray()
        self._has_output_or_end = asyncio.Event()
        self._waiting_input = bytearray()
        self._loop = asyncio.get_running_loop()
        os.set_blocking(terminal_fd, False)
        self._loop.add_reader(terminal_fd, self._read_terminal)

    @classmethod
    def spawn(cls, argv: list[str], *, cwd: Path, rows: int, cols: int, env: Mapping[str, str] | None = None) -> PtyProcess:
        """Start *argv* in *cwd* on a new PTY of *rows* x *cols*, *env* default `terminal_environment()`. Call from a running loop."""
        terminal_fd, child_fd = os.openpty()
        set_terminal_size(terminal_fd, rows, cols)
        try:
            process = subprocess.Popen(
                argv,
                stdin=child_fd,
                stdout=child_fd,
                stderr=child_fd,
                cwd=cwd,
                env=terminal_environment() if env is None else env,
                start_new_session=True,
                preexec_fn=claim_controlling_terminal,
            )
        except BaseException:
            os.close(terminal_fd)
            raise
        finally:
            os.close(child_fd)
        return cls(process, terminal_fd)

    async def read_output(self) -> bytes | None:
        """All output waiting, None once when the terminal has closed and its output is taken."""
        await self._has_output_or_end.wait()
        is_closed = self._terminal_fd < 0
        is_at_end = is_closed and not self._waiting_output
        if is_at_end:
            self._has_output_or_end.clear()
            return None
        output = bytes(self._waiting_output)
        self._waiting_output.clear()
        if is_closed:  # the event stays set for the end
            return output
        self._has_output_or_end.clear()
        is_reading_paused = len(output) >= _PAUSE_READING_BYTES
        if is_reading_paused:
            self._loop.add_reader(self._terminal_fd, self._read_terminal)
        return output

    def write_input(self, data: bytes) -> None:
        """Forward keystrokes without blocking, dropped once the terminal has closed."""
        if not data or self._terminal_fd < 0:
            return
        is_already_waiting = bool(self._waiting_input)
        self._waiting_input += data
        if not is_already_waiting:
            self._loop.add_writer(self._terminal_fd, self._write_terminal)
            self._write_terminal()

    def resize(self, rows: int, cols: int) -> None:
        if self._terminal_fd >= 0:
            set_terminal_size(self._terminal_fd, rows, cols)

    def is_in_foreground(self) -> bool:
        """The process itself holds the terminal, no job it started runs in the foreground (a shell at its prompt)."""
        try:
            return self._terminal_fd >= 0 and os.tcgetpgrp(self._terminal_fd) == self._process.pid
        except OSError:
            return False

    @property
    def returncode(self) -> int | None:
        return self._process.poll()

    async def wait(self) -> int:
        return await asyncio.to_thread(self._process.wait)

    async def close(self) -> None:
        """Hang up the terminal and the process group (an interactive shell ignores SIGTERM), kill the group when it
        outlives the grace period. The terminal goes first: a TUI on a live terminal waits for replies nobody sends."""
        self._stop_reading()
        if self._process.poll() is None:
            self._signal_group(signal.SIGHUP)
            try:
                await asyncio.to_thread(self._process.wait, _SHUTDOWN_SECONDS)
            except subprocess.TimeoutExpired:
                self._signal_group(signal.SIGKILL)
                await asyncio.to_thread(self._process.wait)

    def _signal_group(self, signal_number: signal.Signals) -> None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(self._process.pid, signal_number)

    def _read_terminal(self) -> None:
        """Collect what the terminal has to give, about `_READ_BYTES_PER_TURN` at most so other work gets its turn."""
        enough_bytes = len(self._waiting_output) + _READ_BYTES_PER_TURN
        while len(self._waiting_output) < enough_bytes:
            try:
                data = os.read(self._terminal_fd, _READ_BYTES_PER_TURN)
            except BlockingIOError:  # nothing more for now, not the end
                break
            except OSError:  # EIO once the child side of the PTY is closed
                data = b""
            if not data:
                self._stop_reading()
                return
            self._waiting_output += data
            self._has_output_or_end.set()
        if len(self._waiting_output) >= _PAUSE_READING_BYTES:
            self._loop.remove_reader(self._terminal_fd)

    def _write_terminal(self) -> None:
        try:
            written_bytes = os.write(self._terminal_fd, self._waiting_input)
            del self._waiting_input[:written_bytes]
        except BlockingIOError:
            # A hung-up terminal takes nothing but stays writable: keeping the writer would spin the loop
            if is_hung_up(self._terminal_fd):
                self._waiting_input.clear()
        if not self._waiting_input:
            self._loop.remove_writer(self._terminal_fd)

    def _stop_reading(self) -> None:
        if self._terminal_fd < 0:
            return
        self._loop.remove_reader(self._terminal_fd)
        self._loop.remove_writer(self._terminal_fd)
        self._waiting_input.clear()
        os.close(self._terminal_fd)
        self._terminal_fd = -1
        self._has_output_or_end.set()
