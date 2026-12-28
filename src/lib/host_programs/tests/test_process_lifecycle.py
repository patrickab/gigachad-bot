import asyncio
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading

import pytest

from lib.foundation.process_owner import BACKEND_ONLY_ENV, OWNER_VARIABLE, owned_environment, reap_orphans
from lib.host_programs.jupyter import JupyterHost
from lib.host_programs.plugins import Plugin, PluginHost
from lib.host_programs.pty_process import PtyProcess
from tests.support.processes import SRC, backend_process_fixture, is_running, reaper_lock_fixture, requires_proc, still_running  # noqa: F401

# These tests orphan processes and sweep the machine: one at a time across test suites
pytestmark = [requires_proc, pytest.mark.usefixtures("reaper_lock")]

_NO_MARK = {name: value for name, value in os.environ.items() if name != OWNER_VARIABLE}


@pytest.fixture
def sleepers():
    started: list[subprocess.Popen] = []

    def sleep(env: dict[str, str]) -> int:
        started.append(subprocess.Popen(["sleep", "600"], env=env))  # noqa: S607
        return started[-1].pid

    yield sleep
    for process in started:
        process.kill()
        process.wait()


def test_what_a_killed_backend_left_behind_is_reaped_with_its_descendants_and_nothing_else(backend_process, sleepers):
    backend, started = backend_process("""
        import json, os, subprocess, time
        from lib.foundation.process_owner import owned_environment
        marked = subprocess.Popen(["sh", "-c", "sleep 600 & echo $!; wait"], env=owned_environment(os.environ), stdout=subprocess.PIPE)
        unmarked = subprocess.Popen(["sleep", "600"])
        print(json.dumps({"child": marked.pid, "grandchild": int(marked.stdout.readline()), "unmarked": unmarked.pid}), flush=True)
        time.sleep(600)
    """)
    owned = sleepers(owned_environment(_NO_MARK))
    backend.kill()
    backend.wait()

    reaped = reap_orphans()

    assert {started["child"], started["grandchild"]} <= set(reaped)
    assert still_running([started["child"], started["grandchild"]], 5) == []
    assert started["unmarked"] not in reaped
    assert owned not in reaped
    assert is_running(started["unmarked"])
    assert is_running(owned)
    os.kill(started["unmarked"], signal.SIGKILL)


def test_a_mark_naming_a_pid_that_now_runs_another_process_counts_as_ended(sleepers):
    reused = sleepers({**_NO_MARK, OWNER_VARIABLE: f"{os.getpid()}:1"})  # this pid, another start time
    unreadable = sleepers({**_NO_MARK, OWNER_VARIABLE: "not a process"})

    reaped = reap_orphans()

    assert reused in reaped
    assert unreadable not in reaped
    assert is_running(unreadable)


def test_the_reaper_spares_itself_and_its_ancestors_whatever_their_mark():
    gone = {**_NO_MARK, OWNER_VARIABLE: "999999999:1"}  # no pid that high: an owner that ended
    script = (
        "import json, os; from lib.foundation.process_owner import reap_orphans; "
        "print(json.dumps([os.getpid(), os.getppid(), reap_orphans()]))"
    )

    shell = subprocess.run(  # noqa: S603
        ["sh", "-c", f'{sys.executable} -c "$0"; true', script], cwd=SRC, env=gone, capture_output=True, text=True, check=True
    )

    reaper, parent, reaped = json.loads(shell.stdout)
    assert reaper not in reaped
    assert parent not in reaped


def test_stop_owned_ends_what_is_left_of_the_backends_own_children_only(backend_process):
    _, started = backend_process("""
        import json, os, subprocess, time
        from lib.foundation.process_owner import owned_environment, stop_owned
        marked = subprocess.Popen(["sleep", "600"], env=owned_environment(os.environ))
        unmarked = subprocess.Popen(["sleep", "600"])
        stopped = stop_owned()
        marked.wait()
        print(json.dumps({"marked": marked.pid, "unmarked": unmarked.pid, "stopped": stopped}), flush=True)
        time.sleep(600)
    """)

    assert started["stopped"] == [started["marked"]]
    assert is_running(started["unmarked"])
    os.kill(started["unmarked"], signal.SIGKILL)


def environment_of(pid: int) -> dict[str, str]:
    entries = Path(f"/proc/{pid}/environ").read_bytes().decode().split("\0")
    return dict(entry.split("=", 1) for entry in entries if entry)


def terminal_program_environment(folder: Path) -> dict[str, str]:
    async def run() -> dict[str, str]:
        terminal = PtyProcess.spawn(["sleep", "600"], cwd=folder, rows=24, cols=80)
        try:
            return environment_of(terminal._process.pid)
        finally:
            await terminal.close()

    return asyncio.run(run())


def open_file_descriptors() -> set[str]:
    return set(os.listdir("/proc/self/fd"))


async def test_waiting_for_a_terminal_process_answers_its_exit_code(tmp_path):
    terminal = PtyProcess.spawn(["/bin/sh", "-c", "read line; exit 7"], cwd=tmp_path, rows=24, cols=80)
    try:
        waiting = asyncio.create_task(terminal.wait())
        await asyncio.sleep(0)
        assert not waiting.done()
        terminal.write_input(b"\n")

        assert await asyncio.wait_for(waiting, 10) == 7
    finally:
        await terminal.close()


@pytest.mark.parametrize("is_exit_noticed", [False, True])
async def test_a_terminal_process_that_ended_before_the_wait_answers_its_exit_code(tmp_path, is_exit_noticed):
    terminal = PtyProcess.spawn(["/bin/sh", "-c", "exit 7"], cwd=tmp_path, rows=24, cols=80)
    try:
        os.waitid(os.P_PID, terminal._process.pid, os.WEXITED | os.WNOWAIT)
        if is_exit_noticed:
            assert terminal.returncode == 7

        assert await asyncio.wait_for(terminal.wait(), 10) == 7
    finally:
        await terminal.close()


async def test_a_cancelled_wait_for_a_terminal_process_leaves_nothing_behind(tmp_path):
    terminal = PtyProcess.spawn(["sleep", "600"], cwd=tmp_path, rows=24, cols=80)
    try:
        before = open_file_descriptors(), threading.active_count()
        waiting = asyncio.create_task(terminal.wait())
        await asyncio.sleep(0)
        waiting.cancel()
        await asyncio.wait([waiting])

        assert waiting.cancelled()
        assert (open_file_descriptors(), threading.active_count()) == before
        assert terminal.returncode is None
    finally:
        await terminal.close()


def jupyter_server_environment(folder: Path) -> dict[str, str]:
    host = JupyterHost(folder)
    try:
        return environment_of(host.ensure_running().process.pid)
    finally:
        host.stop()


def plugin_environment(folder: Path) -> dict[str, str]:
    (folder / "server.py").write_text(
        "import os\nfrom gigachad_plugin import action\n\n@action\ndef environment():\n    return dict(os.environ)\n"
    )

    async def run() -> object:
        host = PluginHost()
        try:
            return await host.call(Plugin("frog", "lab", folder, "Lab", ""), None, "environment", {})
        finally:
            await host.close()

    return asyncio.run(run())


@pytest.mark.parametrize("started_environment", [terminal_program_environment, jupyter_server_environment, plugin_environment])
def test_a_users_program_gets_the_backends_environment_without_what_only_the_backend_has(started_environment, tmp_path, monkeypatch):
    for name in BACKEND_ONLY_ENV:
        monkeypatch.setenv(name, "backend-only")
    monkeypatch.setenv("LIFECYCLE_TEST_INHERITED", "kept")

    environment = started_environment(tmp_path)

    assert BACKEND_ONLY_ENV.isdisjoint(environment)
    assert environment["LIFECYCLE_TEST_INHERITED"] == "kept"


@pytest.mark.skipif(shutil.which("nvim") is None, reason="nvim is not installed")
def test_neovim_ends_when_the_backend_is_killed(backend_process, tmp_path, monkeypatch):
    for variable in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME"):
        monkeypatch.setenv(variable, str(tmp_path / variable.lower()))  # an empty config, never the developer's
    (tmp_path / "xdg_config_home" / "nvim").mkdir(parents=True)
    backend, started = backend_process(f"""
        import asyncio, json
        from pathlib import Path
        from lib.host_programs.neovim_session import NeovimSession

        async def main():
            session = NeovimSession.spawn("a.md", "# a\\n", rows=24, cols=80, cwd=Path({str(tmp_path)!r}))

            async def save(path, text):
                return text

            await session.connect(save, lambda text: None)
            terminal = session._terminal._process.pid
            tasks = Path(f"/proc/{{terminal}}/task").iterdir()
            children = [int(pid) for task in tasks for pid in (task / "children").read_text().split()]
            print(json.dumps({{"pids": [terminal, *children], "workdir": str(session._workdir)}}), flush=True)
            await asyncio.sleep(600)

        asyncio.run(main())
    """)

    backend.kill()
    backend.wait()

    assert still_running(started["pids"], 5) == []
    shutil.rmtree(started["workdir"])  # the private copies a killed backend could not delete
