"""Pi's agent folder and the memory store are found where their variables point (contract home-folders)."""

from pathlib import Path

import pytest

import config
from lib.factory_client.factory_changes import FactoryChanges, factory_home
from lib.host_files.host_access import is_secret_path
from lib.model_access import pi_models_json, pi_session_files, usage_report
from lib.threads import factory_sessions
from tests.support.threads import idle_all_threads_events_fixture, repository_store_fixture  # noqa: F401

# Built before any test sets a variable, as the backend builds its one watch at import.
IMPORTED_WATCH = FactoryChanges()

# Per case the values of `PI_CODING_AGENT_DIR` and `MEMORY_STORE_ROOT`, and the folders below the home they lead to.
DEFAULT_FOLDERS = (".pi/agent", ".pi/memory_store")
CASES = {
    "moved": (("{home}/pi", "{home}/memory"), ("pi", "memory")),
    "moved below ~": (("~/pi", "~/memory"), ("pi", "memory")),
    "empty": (("", ""), DEFAULT_FOLDERS),
    "unset": (None, DEFAULT_FOLDERS),
}


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


@pytest.fixture(params=CASES.values(), ids=CASES.keys())
def folders(request: pytest.FixtureRequest, home: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """The agent folder and the memory store the variables lead to."""
    values, (agent_dir, memory_store) = request.param
    if values is None:
        monkeypatch.delenv("PI_CODING_AGENT_DIR")
        monkeypatch.delenv("MEMORY_STORE_ROOT")
    else:
        monkeypatch.setenv("PI_CODING_AGENT_DIR", values[0].format(home=home))
        monkeypatch.setenv("MEMORY_STORE_ROOT", values[1].format(home=home))
    return home / agent_dir, home / memory_store


def test_helpers_and_session_roots_follow_the_variables(folders: tuple[Path, Path], home: Path) -> None:
    agent_dir, memory_store = folders

    assert (config.pi_agent_dir(), config.memory_store_root()) == folders
    assert factory_home() == agent_dir / "factory"
    assert pi_models_json.models_json_path() == agent_dir / "models.json"
    assert factory_sessions.terminal_session_roots() == (agent_dir / "sessions",)
    assert pi_session_files.interactive_session_roots() == (agent_dir / "sessions", agent_dir / "sessions-archive")
    assert pi_session_files.session_roots() == (
        agent_dir / "sessions",
        agent_dir / "sessions-archive",
        home / ".omp" / "agent" / "sessions",
        agent_dir / "factory",
        memory_store,
    )


def test_usage_reads_the_sessions_of_the_agent_folder(folders: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    session = folders[0] / "sessions" / "--repo--" / "s1.jsonl"
    session.parent.mkdir(parents=True)
    session.touch()
    monkeypatch.setattr(usage_report, "_ROOTS", ())

    assert set(usage_report._files_on_disk()) == {str(session)}


def test_the_factory_watch_follows_the_variables(folders: tuple[Path, Path]) -> None:
    agent_dir, memory_store = folders
    tasks = agent_dir / "factory" / "tasks"
    brainstorm_log = memory_store / "repo" / "brainstorm" / "run"
    for folder in (tasks, brainstorm_log):
        folder.mkdir(parents=True)

    assert IMPORTED_WATCH.watch_set().reported == {str(tasks.parent), str(tasks), str(brainstorm_log)}


def test_pi_credentials_are_secret_in_the_agent_folder(folders: tuple[Path, Path], home: Path) -> None:
    agent_dir, _ = folders

    assert is_secret_path(agent_dir / "auth.json")
    assert is_secret_path(agent_dir / "auth.json.lock")
    assert is_secret_path(home / ".pi" / "agent" / "auth.json")
    assert not is_secret_path(agent_dir / "settings.json")
    assert not is_secret_path(home / "project" / "auth.json")


def test_pi_credentials_are_secret_behind_a_linked_agent_folder(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (home / "real").mkdir()
    (home / "link").symlink_to(home / "real")
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(home / "link"))

    assert is_secret_path(home / "real" / "auth.json")
