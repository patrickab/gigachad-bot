"""Reading the factory's state causes no change notice, else every open page would answer its own reads with more reads.

The real `factory` CLI reads seeded records in a temporary home while `lib.factory_client.factory_changes` watches them.
"""

import asyncio
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from lib.factory_client.factory_changes import FactoryChanges
from tests.support.git import git
from tests.test_factory_changes import WINDOW_SECONDS, Notices, write_as_one_event

FACTORY_PACKAGE = Path(__file__).resolve().parents[1] / "packages" / "agent-factory"
CLI = FACTORY_PACKAGE / "src" / "cli.ts"
TASK_ID = "40000000-0000-4000-8000-000000000001"
WAVE_ID = "30000000-0000-4000-8000-000000000001"
WORKSPACE_ID = "50000000-0000-4000-8000-000000000001"
CREATED_AT = "2026-01-01T00:00:00.000Z"

SEED_SCRIPT = """
import { mkdir } from "node:fs/promises";
import { basename } from "node:path";
import { registerRepo } from "./src/base/home.ts";
import { writeAtomic } from "./src/base/util.ts";
import { openBrainstorm } from "./src/plan/brainstorm.ts";
import { createPlanStore } from "./src/plan/plan-store.ts";
import { tasksDir, writeTask } from "./src/task/tasks.ts";
import { appendWaveEvent, createWave } from "./src/wave/wave-store.ts";
import { workspacesDir } from "./src/workspace/workspaces.ts";

const { repo, base, sessions, task, wave, workspace, createdAt } = JSON.parse(process.argv.at(-1));
await registerRepo(repo);
await writeTask({
  id: task, repo, branch: "task-a", title: "feat: Task a", sessionId: "session-a", sessionDir: sessions,
  createdAt, tag: "one", plan: null, wave: null, origin: null, start: "",
});

const { logs } = await openBrainstorm(repo);
await logs.idea.add({ title: "an idea", text: "t" }, "user");
await createPlanStore(repo, "a-plan", repo, undefined);
const plan = `${basename(repo)}/a-plan`;
await logs.plan.add({ plan_name: "a-plan", approved: "yes" }, "user");
await logs.plan.edit("plan-1", { factory_plans: [plan] }, "factory", 1);

await createWave({
  id: wave, repo, tag: "one", plan, title: "feat: Wave", request: "r", branch: "wave", target: "main", base,
  origin: null, createdAt, overrides: {},
});
const taskSpec = { key: "a", title: "feat: Task a", request: "r", after: [], review: true, id: task };
await appendWaveEvent(wave, { kind: "tasks", tasks: [taskSpec] });

// The first read ever makes this folder, which is a notice once; its file, written by later reads, is none.
await mkdir(`${tasksDir()}/index`, { recursive: true });

await mkdir(workspacesDir(), { recursive: true });
const record = {
  id: workspace, repo, title: "work", owner: null, branch: "workspace", target: "main", path: null, state: "open",
  conflict: null, lastLand: null, review: null, createdAt, lastActiveAt: createdAt, costs: [],
};
await writeAtomic(`${workspacesDir()}/${workspace}.json`, JSON.stringify(record));
"""


class Factory:
    """A factory with one record of each kind in a home of its own, its repository looking like the factory's own."""

    def __init__(self, home: Path) -> None:
        self.root = home / "agent" / "factory"
        self.memory_store = home / "memory_store"
        self.repo = home / "repo"
        self._environment = {
            "PATH": os.environ["PATH"],
            "HOME": str(home),
            "PI_CODING_AGENT_DIR": str(home / "agent"),
            "MEMORY_STORE_ROOT": str(self.memory_store),
        }

    def seed(self) -> None:
        (self.repo / "src").mkdir(parents=True)
        (self.repo / "factory.yaml").write_text("gates: []\n")
        (self.repo / "package.json").write_text('{"name": "agent-factory"}')
        (self.repo / "src" / "release.ts").write_text("")
        git(self.repo, "init", "--quiet", "-b", "main")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "--quiet", "-m", "init")
        for branch in ("master", "wave", "workspace"):
            git(self.repo, "branch", branch)
        seeds = {
            "repo": str(self.repo), "base": git(self.repo, "rev-parse", "main"), "sessions": str(self.root / "sessions"),
            "task": TASK_ID, "wave": WAVE_ID, "workspace": WORKSPACE_ID, "createdAt": CREATED_AT,
        }
        self._run("bun", "-e", SEED_SCRIPT, json.dumps(seeds))

    def drop_folds(self) -> None:
        """Remove the logs' kept folds, so that the next reads write them again."""
        for root in (self.root, self.memory_store):
            for fold in root.rglob("*.fold"):
                fold.unlink()

    def read(self, action: str, params: dict[str, str]) -> dict:
        answer = json.loads(self._run("bun", str(CLI), action, json.dumps(params), "--call"))
        assert "result" in answer, answer
        return answer["result"]

    def _run(self, *command: str) -> str:
        ended = subprocess.run(command, cwd=FACTORY_PACKAGE, env=self._environment, capture_output=True, text=True, check=False)
        assert ended.returncode == 0, ended.stderr + ended.stdout
        return ended.stdout


@pytest.mark.skipif(shutil.which("bun") is None, reason="needs bun")
async def test_the_reads_of_open_pages_cause_no_notice(tmp_path):
    factory = Factory(tmp_path)
    factory.seed()
    task_record = factory.root / "tasks" / f"{TASK_ID}.json"
    repo = {"repo": str(factory.repo)}
    reads = {
        "waves.list": repo,
        "tasks.list": repo,
        "brainstorm.get": repo,
        "workspaces.get": {"id": WORKSPACE_ID},
        "workspaces.list": repo,
        "release.status": repo,
    }
    notices = Notices(FactoryChanges(factory.root, factory.memory_store, window_seconds=WINDOW_SECONDS))
    try:
        await notices.running(factory.root / "tasks" / "probe")
        factory.drop_folds()
        await notices.quiet_count()

        answers, counts_so_far = {}, {}
        for action, params in reads.items():
            answers[action] = await asyncio.to_thread(factory.read, action, params)
            counts_so_far[action] = notices.count
        await asyncio.to_thread(factory.read, "waves.list", repo | {"origin": "session-a"})
        counts_so_far["waves.list of a session"] = notices.count
        notice_count = await notices.quiet_count()

        assert notice_count == 0, f"notices counted when each read ended: {counts_so_far}"
        assert (factory.root / "tasks" / "index" / "records.jsonl").exists()
        assert (factory.root / "waves" / "index" / "origins.jsonl").exists()
        assert [wave["id"] for wave in answers["waves.list"]["waves"]] == [WAVE_ID]
        assert [task["id"] for task in answers["tasks.list"]["tasks"]] == [TASK_ID]
        assert [workspace["id"] for workspace in answers["workspaces.list"]["workspaces"]] == [WORKSPACE_ID]

        write_as_one_event(task_record, task_record.read_text().replace("feat: Task a", "feat: Task b"), tmp_path)
        assert await notices.quiet_count() == 1
        assert notices.topics == {f"task:{TASK_ID}"}
    finally:
        notices.close()
