"""Processes that tests start, orphan and watch (package foundation)."""

from collections.abc import Iterator, Mapping
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import time
from typing import Any

import pytest

from lib.foundation import heavy_jobs
from lib.foundation.process_owner import OWNER_VARIABLE, reap_orphans

SRC = Path(__file__).resolve().parents[2] / "src"
requires_proc = pytest.mark.skipif(not Path("/proc/self/environ").exists(), reason="reads processes from /proc (Linux)")


# Bare sockets: importing `http.server` takes longer than all the rest of a server's start.
SERVE = """
import socket, sys
def serve(port, body_of):
    listener = socket.create_server(("127.0.0.1", int(port)))
    while True:
        connection, _ = listener.accept()
        with connection:
            request = connection.recv(65536).split()
            if not request:  # connected and left
                continue
            body = body_of(request[1].decode())
            status = "404 Not Found" if body is None else "200 OK"
            connection.sendall(f"HTTP/1.0 {status}\\r\\n\\r\\n".encode() + (body or b""))
"""
FILES = f"""{SERVE}
def read(path):
    try:
        return open(path[1:], "rb").read()
    except FileNotFoundError:
        return None
serve(sys.argv[1], read)
"""


def server_command(code: str, port: str) -> list[str]:
    """The command of a server that runs *code*, which starts with `SERVE`."""
    return [sys.executable, "-S", "-c", code, port]


def file_server(port: str) -> list[str]:
    """The command of a server of the files in its working directory."""
    return server_command(FILES, port)


def is_running(pid: int) -> bool:
    """Whether *pid* runs, a zombie waiting for its parent does not."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    return stat[stat.rindex(")") + 2] != "Z"


def still_running(pids: list[int], seconds: float) -> list[int]:
    """The *pids* that still run after waiting up to *seconds* for all of them to end."""
    deadline = time.monotonic() + seconds
    while (running := [pid for pid in pids if is_running(pid)]) and time.monotonic() < deadline:
        time.sleep(0.1)
    return running


@pytest.fixture(name="heavy_jobs_libraries")
def heavy_jobs_libraries_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A current environment of the heavy jobs in a checkout of its own, and its folder of libraries for stand-ins.

    The real programs of `src/heavy_jobs/` run in it. Only its Python finds what lies in the folder.
    """
    checkout, libraries, commands = tmp_path / "checkout", tmp_path / "libraries", tmp_path / "commands"
    python = checkout / heavy_jobs.PROJECT / ".venv/bin/python"
    for folder in (python.parent, libraries, commands):
        folder.mkdir(parents=True)
    for program in (SRC / "heavy_jobs").glob("*.py"):
        (checkout / heavy_jobs.PROJECT / program.name).symlink_to(program)
    scripts = {python: f'PYTHONPATH="{libraries}" exec "{sys.executable}" "$@"', commands / "uv": "exit 0"}
    for path, script in scripts.items():
        path.write_text(f"#!/bin/sh\n{script}\n")
        path.chmod(0o755)
    monkeypatch.setattr(heavy_jobs, "CHECKOUT", checkout)
    monkeypatch.setenv("PATH", str(commands), prepend=os.pathsep)
    heavy_jobs.reset_cancel()
    yield libraries
    heavy_jobs.reset_cancel()


@pytest.fixture(name="reaper_lock")
def reaper_lock_fixture() -> Iterator[None]:
    """Held by a test that orphans marked processes or runs `reap_orphans`: the sweep is machine-wide, so a test suite
    running beside this one (another factory task, another xdist worker) would take or spare the wrong processes. Not in
    the temp dir: each run of `factory/gates.sh` has one of its own."""
    with open("/tmp/gigachad-test-reaper.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@pytest.fixture(name="backend_process")
def backend_process_fixture(reaper_lock: None):
    """`start(script, env=None)` runs *script* from `src` as an unmarked backend-like parent, killed and reaped at teardown."""
    started: list[subprocess.Popen] = []

    def start(script: str, env: Mapping[str, str] | None = None) -> tuple[subprocess.Popen, Any]:
        environment = {name: value for name, value in (env or os.environ).items() if name != OWNER_VARIABLE}
        process = subprocess.Popen(  # noqa: S603
            [sys.executable, "-c", textwrap.dedent(script)], cwd=SRC, env=environment, stdout=subprocess.PIPE, text=True
        )
        started.append(process)
        line = process.stdout.readline()
        assert line, f"the backend exited with {process.wait()} before it printed"
        return process, json.loads(line)

    yield start
    for process in started:
        process.kill()
        process.wait()
    reap_orphans()
