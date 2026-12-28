"""What every test gets without asking: a stripped environment, scratch folders and a database per xdist worker.

Also spreads slow test files over the xdist workers.
"""

# Import no module of `lib`, not even through a helper: the test selection would count it as used by every test.

from collections.abc import Iterator
import gc
import os
from pathlib import Path
import shutil
from typing import TYPE_CHECKING

import psycopg
from psycopg.conninfo import conninfo_to_dict, make_conninfo
import pytest
from xdist.scheduler import LoadFileScheduling

import tests  # noqa: F401 - strips the host's environment

if TYPE_CHECKING:
    from xdist.remote import Producer
    from xdist.workermanage import WorkerController

# Longest first: started late, one of them keeps a single worker busy after the others ended (`factory/gates.sh --times`).
LONG_FILES = ("tests/test_gates_selection.py", "tests/test_gates_named_runs.py", "tests/test_redeploy.py")
# Their tests mostly wait and share no module fixture, so each goes to whichever worker is free.
SPREAD_FILES = (
    "tests/test_factory_changes.py",
    "tests/test_gates_reruns.py",
    "src/lib/host_files/tests/test_checkout_watch.py",
    "tests/test_file_watch.py",
)


class SpreadingFileScheduling(LoadFileScheduling):
    """xdist's `loadfile` distribution, except for `LONG_FILES` and `SPREAD_FILES`."""

    def _split_scope(self, nodeid: str) -> str:
        return nodeid if nodeid.startswith(SPREAD_FILES) else super()._split_scope(nodeid)

    def _assign_work_unit(self, node: "WorkerController") -> None:
        for files in (LONG_FILES, SPREAD_FILES):
            first = next((scope for scope in self.workqueue if scope.startswith(files)), None)
            if first is not None:
                self.workqueue.move_to_end(first, last=False)
                break
        super()._assign_work_unit(node)


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_make_scheduler(config: pytest.Config, log: "Producer") -> LoadFileScheduling | None:
    """`--dist loadfile` spreads the files that wait; every other distribution stays xdist's own."""
    return SpreadingFileScheduling(config, log) if config.getoption("dist") == "loadfile" else None


@pytest.hookimpl(wrapper=True)
def pytest_collection() -> Iterator[None]:
    """Collect with the garbage collector off and keep what stays loaded out of its later runs."""
    # Collected modules and items live to the end, yet each collector run would visit them: costly CPU time.
    gc.disable()
    try:
        return (yield)
    finally:
        gc.freeze()
        gc.enable()


@pytest.fixture
def scratch_root(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """One folder for all scratch folders of a test, removed with it."""
    # One, as `mktemp` lists all earlier folders to number the next. Pytest's retention covers `tmp_path` alone.
    root = tmp_path_factory.mktemp("scratch")
    yield root
    shutil.rmtree(root, ignore_errors=True)


@pytest.fixture(autouse=True)
def scratch_state_home(scratch_root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A scratch state home, so registering threads never appends to the real record of created threads."""
    state_home = scratch_root / "state-home"
    state_home.mkdir()
    monkeypatch.setenv("XDG_STATE_HOME", str(state_home))
    return state_home


@pytest.fixture(autouse=True)
def scratch_pi_agent_dir(scratch_root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A scratch Pi agent dir, so no test writes the user's `~/.pi/agent` (Ollama's `models.json` sync)."""
    agent_dir = scratch_root / "pi-agent"
    agent_dir.mkdir()
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(agent_dir))
    return agent_dir


@pytest.fixture(autouse=True)
def scratch_memory_store(scratch_root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A scratch memory store, so no test reads the user's `~/.pi/memory_store`."""
    store_root = scratch_root / "memory-store"
    store_root.mkdir()
    monkeypatch.setenv("MEMORY_STORE_ROOT", str(store_root))
    return store_root


@pytest.fixture(scope="session")
def worker_database_url() -> Iterator[str | None]:
    """`POSTGRES_TEST_DATABASE_URL`, or under pytest-xdist a temporary database of the worker's own on that server."""
    # Tests truncate and listen on the database, so workers must never share one.
    url = os.environ.get("POSTGRES_TEST_DATABASE_URL")
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    if not url or not worker:
        yield url
        return
    name = f"{conninfo_to_dict(url)['dbname']}_{worker}"
    admin = make_conninfo(url, dbname="postgres")
    with psycopg.connect(admin, autocommit=True) as connection:
        connection.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
        connection.execute(f'CREATE DATABASE "{name}"')
    try:
        yield make_conninfo(url, dbname=name)
    finally:
        with psycopg.connect(admin, autocommit=True) as connection:
            connection.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
