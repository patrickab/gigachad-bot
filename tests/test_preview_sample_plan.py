"""A claimed app's sample plan is read through the stand-in for the `factory` command, and nothing leaves the app's data folder.

The records come from the real factory modules and the answers from the real CLI of this checkout; HOME is an empty folder
in the place of the owner's.
"""

import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import pytest

from lib.previews.preview_plans import FedFolders
from tests.support.git import git
from tests.support.processes import requires_proc

ROOT = Path(__file__).resolve().parents[1]
CALL_SAMPLE = """
from pathlib import Path
import sys
from preview_sample_plan import add_sample_plan
add_sample_plan(*map(Path, sys.argv[1:]))
"""

pytestmark = [requires_proc, pytest.mark.skipif(shutil.which("bun") is None, reason="needs bun")]


class SampledApp:
    """An app's data folder with the sample plan of a repository that has a committed `factory.yaml`."""

    def __init__(self, root: Path) -> None:
        self.data_folder = root / "data"
        self.stores = self.data_folder / "memory_store"
        self.repository = self.data_folder / "sample-repository"
        self.owner_home = root / "owner"
        self.owner_home.mkdir()
        self.repository.mkdir(parents=True)
        (self.repository / "factory.yaml").write_text("gates: []\n")
        git(self.repository, "init", "--quiet", "-b", "main")
        git(self.repository, "add", "-A")
        git(self.repository, "commit", "--quiet", "-m", "init")

    def add_sample_plan(self) -> None:
        arguments = [str(self.repository), str(self.data_folder), str(self.stores)]
        search_path = f"{ROOT / 'src'}:{ROOT / 'factory'}"
        self._run([sys.executable, "-c", CALL_SAMPLE, *arguments], PYTHONPATH=search_path).check_returncode()

    def call(self, action: str, params: dict[str, Any], origin: str | None = None) -> dict[str, Any]:
        """The stand-in's JSON answer: `result` or `error`."""
        command = [str(FedFolders(self.data_folder, self.stores).stand_in), action, json.dumps(params), "--call"]
        ended = self._run(command, **({"PI_SESSION_ID": origin} if origin else {}))
        return json.loads(ended.stdout)

    def _run(self, command: list[str], **variables: str) -> subprocess.CompletedProcess[str]:
        environment = {"PATH": f"{Path(shutil.which('bun') or '').parent}:/usr/bin:/bin", "HOME": str(self.owner_home), **variables}
        return subprocess.run(command, env=environment, capture_output=True, text=True, check=False)


def _processes_naming(folder: Path) -> list[str]:
    """The command lines of the running processes with *folder* in their arguments or environment."""
    found = []
    for process in Path("/proc").glob("[0-9]*"):
        try:
            command, environment = (process / "cmdline").read_bytes(), (process / "environ").read_bytes()
        except OSError:
            continue
        if str(folder).encode() in command + environment:
            found.append(command.decode(errors="replace"))
    return found


@pytest.fixture
def app(tmp_path) -> SampledApp:
    sampled = SampledApp(tmp_path)
    sampled.add_sample_plan()
    return sampled


def test_the_plan_reads_as_one_running_one_blocked_and_one_merged_wave(app):
    repo = {"repo": str(app.repository)}

    waves = app.call("waves.list", repo)["result"]["waves"]
    logs = app.call("brainstorm.get", repo)["result"]["logs"]

    by_stage = {wave["stage"]: wave for wave in waves}
    assert sorted(by_stage) == ["blocked", "building", "merged"] and len(waves) == 3
    assert not any(wave["interrupted"] or task["interrupted"] for wave in waves for task in wave["tasks"])
    assert by_stage["blocked"]["detail"]
    assert all(len(wave["tasks"]) > 1 for wave in waves)
    (plan,) = logs["plan"]["items"]
    assert {wave["plan"] for wave in waves} == set(plan["factory_plans"])
    assert {item["id"] for item in logs["specification"]["items"]} == {name for wave in waves for name in wave["specifications"]}


def test_a_changing_action_is_refused_without_naming_the_owners_plans(app):
    (wave, *_) = app.call("waves.list", {"repo": str(app.repository)})["result"]["waves"]

    error = app.call("waves.cancel", {"id": wave["id"]})["error"]

    assert error["code"] == "refused"
    assert "owner" not in error["message"]


def test_a_new_thread_finds_no_registered_repository_in_any_folder(app, tmp_path):
    """The backend then starts the thread in the folder itself; a branch to start from would make it fail instead."""
    outside = tmp_path / "outside"
    git(tmp_path, "init", "--quiet", str(outside))

    for folder in (app.repository, outside):
        assert app.call("workspaces.open", {"repo": str(folder), "title": "t"})["error"]["code"] == "not_found"
        assert app.call("workspaces.targets", {"repo": str(folder)})["error"]["code"] == "not_found"
    assert app.call("repos.list", {})["result"]["repos"] == [str(app.repository)]


def test_no_change_of_the_brainstorm_starts_a_plan(app):
    repo = {"repo": str(app.repository)}
    refs_before = git(app.repository, "for-each-ref")
    stores_before = sorted(app.stores.glob("*/*"))

    def change(record: str, op: str, **fields: Any) -> dict[str, Any]:
        return app.call("brainstorm.call", {**repo, "record": record, "op": op, **fields}, origin="thread-1")

    specification = {"title": "feat: Another", "requirements": ["r"]}
    draft = change("plan", "add", data={"plan_name": "another", "approved": "no"})
    drafted_goal = change("specification", "add", data={"plan_name": "another", **specification})
    approval = change("plan", "edit", id="plan-2", based_on_seq=draft["result"]["item"]["seq"], data={"approved": "yes"})
    goal_of_started_plan = change("specification", "add", data={"plan_name": "more-conversions", **specification})

    assert drafted_goal["result"]["item"]["plan_name"] == "another"
    assert approval["error"]["code"] == "refused"
    assert goal_of_started_plan == {"result": {"item": None, "started": None}}
    assert len(app.call("waves.list", repo)["result"]["waves"]) == 3
    assert git(app.repository, "for-each-ref") == refs_before
    assert sorted(app.stores.glob("*/*")) == stores_before
    assert _processes_naming(app.data_folder) == []


def test_the_sample_leaves_the_owners_home_empty_and_no_process(app):
    app.call("waves.list", {"repo": str(app.repository)})

    assert list(app.owner_home.iterdir()) == []
    assert _processes_naming(app.data_folder) == []
