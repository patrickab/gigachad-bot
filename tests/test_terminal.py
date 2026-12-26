"""Tests of the terminal socket and its sessions.

- Output costs CPU per line, so only `test_unread_output_stays_bounded_and_arrives_complete` prints past the real limits.
  The tests of a page's progress lower them
"""

import asyncio
import hashlib
from pathlib import Path
import random
import subprocess
import time
from uuid import UUID

import httpx
import pytest
from starlette.websockets import WebSocketDisconnect

from backend import websocket_origin
from backend.identity import RequestIdentity, get_request_identity
from backend.routes import terminal as terminal_route
from lib.host_programs import pty_process
from lib.host_programs.pty_process import PtyProcess
from lib.model_access import genai_host
from lib.threads.thread_owners import ThreadOwners
from tests.support.database import clean_database_fixture, create_user, database_url_fixture, postgres_pool_fixture  # noqa: F401
from tests.support.routes import request_identity, route_client
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

TRUSTED_ORIGIN = {"origin": "http://localhost:2999"}


@pytest.fixture
def shell_home(tmp_path, monkeypatch):
    """`sh` in an empty home, so no profile of the developer runs."""
    monkeypatch.setattr(websocket_origin, "CORS_ORIGINS", ["*"])
    monkeypatch.setenv("SHELL", "/bin/sh")
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


@pytest.mark.parametrize(("has_host_access", "origin"), [(False, "http://localhost:2999"), (True, "https://evil.example")])
def test_session_refuses_untrusted_requests(shell_home, has_host_access, origin):
    client = route_client(terminal_route.router, overrides={get_request_identity: request_identity(has_host_access)})
    with (
        pytest.raises(WebSocketDisconnect) as refused,
        client.websocket_connect("/api/terminal/session", headers={"origin": origin}),
    ):
        pass
    assert refused.value.code == 1008


def test_shell_runs_typed_commands_in_home_and_reports_its_exit_code(shell_home):
    client = route_client(terminal_route.router, overrides={get_request_identity: request_identity()})
    with client.websocket_connect("/api/terminal/session", headers=TRUSTED_ORIGIN) as socket:
        socket.send_json({"type": "open", "rows": 24, "cols": 80})
        socket.send_bytes(b'echo "at-$(pwd)-$((40+2))"\r')
        output = b""
        while f"at-{shell_home}-42".encode() not in output:
            output += socket.receive_bytes()
        socket.send_bytes(b"exit 7\r")
        while (message := socket.receive())["type"] == "websocket.send" and message.get("bytes") is not None:
            pass
        assert message.get("text") == '{"type":"exit","code":7}'
        _read_to_close(socket)


def _read_until(socket, marker: bytes) -> bytes:
    output = b""
    while marker not in output:
        output += socket.receive_bytes()
    return output


def _read_to_close(socket) -> None:
    """Until the route ended: leaving earlier makes the test client cancel it within its clean-up, which can fail the test."""
    while socket.receive()["type"] != "websocket.close":
        pass


def test_escape_leaves_at_the_prompt_and_reaches_a_running_program(shell_home):
    client = route_client(terminal_route.router, overrides={get_request_identity: request_identity()})
    with client.websocket_connect("/api/terminal/session", headers=TRUSTED_ORIGIN) as socket:
        socket.send_json({"type": "open", "rows": 24, "cols": 80})
        socket.send_bytes(b"echo ready-$((1+1))\r")
        _read_until(socket, b"ready-2")
        socket.send_json({"type": "escape"})
        while (message := socket.receive()).get("text") is None:
            pass
        assert message["text"] == '{"type":"leave"}'
        # `cat` holds the foreground and echoes what it gets: the tty shows the Esc as `^[`. Until `cat` started, Esc still leaves
        socket.send_bytes(b"cat\r")
        output = b""
        for _ in range(200):
            socket.send_json({"type": "escape"})
            output += socket.receive().get("bytes") or b""
            if b"^[" in output:
                break
        else:
            pytest.fail("Esc never reached cat")
        socket.send_bytes(b"\r\x04exit\r")  # Ctrl+D ends `cat` only on an empty line
        while '"exit"' not in (socket.receive().get("text") or ""):
            pass
        _read_to_close(socket)


TMUX_SESSION = "gc-0123456789ab"


@pytest.fixture
def pool(clean_database, postgres_pool, monkeypatch):
    monkeypatch.setattr("backend.routes.deps.get_postgres_pool", lambda: postgres_pool)
    return postgres_pool


@pytest.fixture
def terminal_answer(tmp_path, monkeypatch):
    """What genai-host answers for the running processes of `alice-thread`, to be set by the test."""
    answer = {"terminal": None}

    def handle(request: httpx.Request) -> httpx.Response:
        assert (request.url.path, request.url.params["session"]) == ("/tools/running-terminal", "alice-thread")
        return httpx.Response(200, json=answer)

    token_file = tmp_path / "genai-host.token"
    token_file.write_text("token")
    monkeypatch.setenv("GENAI_HOST_TOKEN_FILE", str(token_file))
    monkeypatch.setattr(genai_host, "_transport", httpx.MockTransport(handle))
    return answer


def _tmux(socket_path: Path, *arguments: str) -> str:
    return subprocess.run(["tmux", "-S", socket_path, *arguments], capture_output=True, text=True, check=True).stdout


@pytest.fixture
def process_socket(tmp_path):
    """The tmux socket of a running process `agent-nap` in `TMUX_SESSION`, as the `terminal` tool starts it."""
    socket_path = tmp_path / "tmux.sock"
    _tmux(socket_path, "-f", "/dev/null", "new-session", "-d", "-s", TMUX_SESSION, "-n", "agent-nap", "sleep 600")
    yield socket_path
    _tmux(socket_path, "kill-server")


def _alice(pool) -> UUID:
    alice = create_user(pool)
    ThreadOwners(pool, alice).register("alice-thread")
    return alice


def _thread_terminal(user_id: UUID):
    """The socket `/api/terminal/session` of the login *user_id*."""
    identity = RequestIdentity(user_id, "user@example.test", None, has_host_access=True)
    client = route_client(terminal_route.router, overrides={get_request_identity: identity})
    return client.websocket_connect("/api/terminal/session", headers=TRUSTED_ORIGIN)


OPEN_ALICES_THREAD = {"type": "open", "rows": 24, "cols": 80, "thread": "alice-thread"}


def test_a_threads_running_processes_are_attached_on_the_tools_own_tmux_server(shell_home, pool, terminal_answer, process_socket):
    terminal_answer["terminal"] = {"socketPath": str(process_socket), "session": TMUX_SESSION}
    with _thread_terminal(_alice(pool)) as socket:
        socket.send_json(OPEN_ALICES_THREAD)
        _read_until(socket, b"agent-nap")
        assert _tmux(process_socket, "list-clients", "-F", "#{session_name}/#{window_name}") == f"{TMUX_SESSION}/agent-nap\n"
        assert _tmux(process_socket, "list-sessions", "-F", "#{session_name}") == f"{TMUX_SESSION}\n"
        _tmux(process_socket, "detach-client", "-s", TMUX_SESSION)
        _read_to_close(socket)


@pytest.mark.parametrize(
    ("is_owner", "code", "reason"),
    [(False, 1008, "Thread not found"), (True, 1000, "The agent's processes have ended.")],
    ids=["another user's thread", "no running process"],
)
def test_a_login_without_running_processes_gets_no_terminal(shell_home, pool, terminal_answer, is_owner, code, reason):
    alice = _alice(pool)
    with _thread_terminal(alice if is_owner else create_user(pool)) as socket, pytest.raises(WebSocketDisconnect) as closed:
        socket.send_json(OPEN_ALICES_THREAD)
        socket.receive_bytes()
    assert (closed.value.code, closed.value.reason) == (code, reason)


async def test_close_ends_a_shell_that_ignores_sigterm(tmp_path):
    ready = tmp_path / "ready"
    shell = PtyProcess.spawn(["/bin/sh", "-c", f"trap '' TERM; touch {ready}; sleep 30"], cwd=Path(tmp_path), rows=24, cols=80)
    while not ready.exists():
        await asyncio.sleep(0.01)
    started = time.monotonic()
    await shell.close()
    assert time.monotonic() - started < 1
    assert await shell.read_output() is None


STALLED_SECONDS = 0.5
MAX_WAITING_BYTES = 1024 * 1024
LOWERED_LIMIT_BYTES = 64 * 1024
LINES_PER_ROUND = 2000
PRINTED_ROUND = "".join(f"{number}\r\n" for number in range(1, LINES_PER_ROUND + 1)).encode()  # what `seq` prints on a terminal


async def _read_to_end(shell: PtyProcess) -> bytes:
    chunks = []
    async with asyncio.timeout(30):
        while (output := await shell.read_output()) is not None:
            chunks.append(output)
    return b"".join(chunks)


async def _printed_rounds(progress: Path, rounds: int, stalled_seconds: float = STALLED_SECONDS) -> int:
    """How many of its *rounds* a program printed, once it is through or its *progress* did not grow for *stalled_seconds*."""
    printed_rounds, grew_at = 0, time.monotonic()
    while not printed_rounds or (printed_rounds < rounds and time.monotonic() - grew_at < stalled_seconds):
        await asyncio.sleep(0.05)
        previous_rounds = printed_rounds
        printed_rounds = progress.read_text().count("\n") if progress.exists() else 0
        if printed_rounds != previous_rounds:
            grew_at = time.monotonic()
    return printed_rounds


async def _spawn_unread_printer(tmp_path: Path, rounds: int) -> tuple[PtyProcess, int]:
    """A program printing `PRINTED_ROUND` *rounds* times, left unread until it stops advancing, and the rounds it got to."""
    progress = tmp_path / "progress"
    script = f"for round in $(seq {rounds}); do echo $round >> {progress}; seq {LINES_PER_ROUND}; done; exit 7"
    shell = PtyProcess.spawn(["/bin/sh", "-c", script], cwd=tmp_path, rows=24, cols=80)
    return shell, await _printed_rounds(progress, rounds)


async def test_unread_output_stays_bounded_and_arrives_complete(tmp_path):
    rounds = 2 * MAX_WAITING_BYTES // len(PRINTED_ROUND)
    shell, rounds_while_unread = await _spawn_unread_printer(tmp_path, rounds)
    try:
        assert rounds_while_unread * len(PRINTED_ROUND) < MAX_WAITING_BYTES
        assert await _read_to_end(shell) == PRINTED_ROUND * rounds
        assert await shell.wait() == 7
    finally:
        await shell.close()
    with pytest.raises(TimeoutError):  # the end is announced once
        await asyncio.wait_for(shell.read_output(), 0.05)


async def test_close_ends_a_program_held_back(tmp_path):
    rounds = 2 * MAX_WAITING_BYTES // len(PRINTED_ROUND)
    shell, rounds_while_unread = await _spawn_unread_printer(tmp_path, rounds)
    await shell.close()
    assert rounds_while_unread < rounds
    assert shell.returncode not in (None, 7)
    assert (PRINTED_ROUND * rounds).startswith(await _read_to_end(shell))


@pytest.mark.parametrize("reports_progress", [True, False])
def test_only_a_page_that_reports_its_progress_holds_the_program_back(shell_home, monkeypatch, reports_progress):
    monkeypatch.setattr(terminal_route, "_MAX_UNPROCESSED_BYTES", LOWERED_LIMIT_BYTES)
    monkeypatch.setattr(pty_process, "_PAUSE_READING_BYTES", LOWERED_LIMIT_BYTES)
    rounds = 6 * LOWERED_LIMIT_BYTES // len(PRINTED_ROUND)
    progress, script = shell_home / "progress", shell_home / "print.sh"
    script.write_text(f"for round in $(seq 1 {rounds}); do echo $round >> {progress}; seq {LINES_PER_ROUND}; done; echo end-$((1+1))")
    client = route_client(terminal_route.router, overrides={get_request_identity: request_identity()})
    with client.websocket_connect("/api/terminal/session", headers=TRUSTED_ORIGIN) as socket:
        socket.send_json({"type": "open", "rows": 24, "cols": 80})
        if reports_progress:
            socket.send_json({"type": "processed", "bytes": 0})
        socket.send_bytes(f"sh {script}\r".encode())
        # A program that is not held back only pauses when the machine is busy, so it gets longer
        stalled_seconds = STALLED_SECONDS if reports_progress else 10
        printed_rounds = asyncio.run(_printed_rounds(progress, rounds, stalled_seconds))
        # What the program printed: the unacknowledged output, what waits in `PtyProcess` and what the terminal itself holds
        is_held_back = printed_rounds * len(PRINTED_ROUND) < 4 * LOWERED_LIMIT_BYTES
        assert is_held_back == reports_progress
        assert reports_progress or printed_rounds == rounds

        output = bytearray()
        while b"end-2" not in output[-1000:]:
            output += socket.receive_bytes()
            if reports_progress:
                socket.send_json({"type": "processed", "bytes": len(output)})
        assert PRINTED_ROUND * rounds in output
        socket.send_bytes(b"exit\r")
        while '"exit"' not in (socket.receive().get("text") or ""):
            pass
        _read_to_close(socket)


async def test_input_left_by_an_ended_program_does_not_spin_the_loop(tmp_path):
    # Prints just enough to pause reading, so the end of the terminal stays unseen until the output is taken
    script = "stty raw -echo; echo ready; sleep 0.3; seq 1 45900; exit 3"
    shell = PtyProcess.spawn(["/bin/sh", "-c", script], cwd=tmp_path, rows=24, cols=80)
    try:
        assert await shell.read_output() == b"ready\n"
        shell.write_input(bytes(500_000))
        assert await shell.wait() == 3
        await asyncio.sleep(0.1)
        cpu_seconds_before = time.process_time()
        await asyncio.sleep(0.5)
        assert time.process_time() - cpu_seconds_before < 0.1
        assert await _read_to_end(shell) == "".join(f"{number}\n" for number in range(1, 45901)).encode()
    finally:
        await shell.close()


async def test_large_input_waits_for_the_program_without_blocking_the_loop(tmp_path):
    pasted = random.Random(0).randbytes(1_000_000)
    may_read, is_reading = tmp_path / "may-read", tmp_path / "is-reading"
    # Gives up waiting after some seconds, so a blocking write fails the test instead of hanging it
    script = f"""stty raw -echo; echo ready
        for attempt in $(seq 1 500); do [ -e {may_read} ] && break; sleep 0.01; done
        touch {is_reading}; head -c {len(pasted)} | sha256sum"""
    shell = PtyProcess.spawn(["/bin/sh", "-c", script], cwd=tmp_path, rows=24, cols=80)
    try:
        while b"ready" not in (await shell.read_output() or pytest.fail("the program ended early")):
            pass
        shell.write_input(pasted[:700_000])
        shell.write_input(pasted[700_000:])
        await asyncio.sleep(0)
        assert not is_reading.exists()
        may_read.touch()
        assert hashlib.sha256(pasted).hexdigest().encode() in await _read_to_end(shell)
    finally:
        await shell.close()
