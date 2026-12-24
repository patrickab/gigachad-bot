/** The full run after a landing, through the actions a client calls: a fake `pi`, the real proof runner, the land runner in this process but for one case. */
import { expect, test } from "bun:test";
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import type { WorkspaceView } from "../answers.ts";
import { callAction } from "../actions/namespaces.ts";
import { modelsPath } from "../base/models.ts";
import { failingLogPath } from "../wave/gates-prove.ts";
import { caseDir, git, registeredRepo, until, useCoreFixture } from "../task/core-test-kit.ts";
import { listTasks } from "../task/tasks.ts";
import { useInProcessRunners } from "./runner-test-kit.ts";
import { findWorkspace } from "./workspaces.ts";

const runners = useInProcessRunners();
useCoreFixture();

const FULL_RUN_TIMEOUT_MS = 90_000;
const TEST_TIMEOUT_MS = 180_000;

const shell = (script: string): string => JSON.stringify(["sh", "-c", script]);

async function repoWith(factoryYaml: string): Promise<string> {
  const repo = await registeredRepo();
  writeFileSync(join(repo, "factory.yaml"), `gates: []\n${factoryYaml}\n`);
  git(repo, "commit", "-qam", "chore: gates");
  return repo;
}

/** Lands a new workspace adding `file`; its view once the full run ended. No view may say `landed` before it names its run. */
async function landAndFollow(repo: string, file: string): Promise<WorkspaceView> {
  const { id, path } = await callAction("workspaces.open", { repo, title: `add ${file}` });
  // Agreed: no committer runs.
  await callAction("workspaces.commitMessage", { id, message: `Add ${file}` });
  writeFileSync(join(path!, file), "new\n");
  expect((await callAction("workspaces.land", { id })).fullRun).toBeNull();
  // The record is watched, not the view: each view runs git.
  await until(async () => (await findWorkspace(id)).state === "landed", FULL_RUN_TIMEOUT_MS);
  expect((await callAction("workspaces.get", { id })).fullRun).not.toBeNull();
  await until(async () => (await findWorkspace(id)).fullRun?.state !== "running", FULL_RUN_TIMEOUT_MS);
  const view = await callAction("workspaces.get", { id });
  expect(view.lastLand).toEqual({ ok: true, commit: git(repo, "rev-parse", "main") });
  return view;
}

test(
  "a failing full run starts one fix task on the landed target that the view names; a second failing run names the same unfinished task",
  async () => {
    const repo = await repoWith(`merge_gates: [${shell("echo rerun: only-this; exit 1")}]`);

    const first = await landAndFollow(repo, "b.txt");

    const [task, ...others] = await listTasks(repo);
    expect(others).toEqual([]);
    expect(first.fullRun).toMatchObject({ state: "failed", failing: "sh -c echo rerun: only-this; exit 1", fixTask: { id: task!.id, title: task!.title } });
    const landedCommit = git(repo, "rev-parse", "main");
    expect(task).toMatchObject({ wave: null, origin: null });
    expect(git(repo, "rev-parse", task!.branch)).toBe(landedCommit);
    for (const fact of [landedCommit, "rerun: only-this", failingLogPath(first.fullRun!.proof)]) expect(task!.start).toContain(fact);

    const second = await landAndFollow(repo, "c.txt");

    expect(second.fullRun).toMatchObject({ state: "failed", fixTask: first.fullRun!.fixTask });
    expect(second.fullRun!.proof).not.toBe(first.fullRun!.proof);
    expect(await listTasks(repo)).toHaveLength(1);

    await callAction("tasks.cancel", { id: task!.id });
    const third = await landAndFollow(repo, "d.txt");
    expect(third.fullRun!.fixTask).not.toBeNull();
    expect(third.fullRun!.fixTask!.id).not.toBe(task!.id);
  },
  TEST_TIMEOUT_MS,
);

test.each([
  // One landing with the real runners: a detached land process that starts a real fix task.
  { head: "another branch", checkout: ["checkout", "-q", "-b", "other"], isIsolated: true },
  { head: "a detached HEAD", checkout: ["checkout", "-q", "--detach"], isIsolated: false },
])(
  "the fix task targets the landed branch while the primary checkout has $head, which stays checked out",
  async ({ checkout, isIsolated }) => {
    if (isIsolated) runners.isolated();
    const repo = await repoWith(`merge_gates: [${shell("exit 1")}]`);
    // The default branch stays main whatever is checked out.
    git(repo, "update-ref", "refs/remotes/origin/main", "main");
    git(repo, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main");
    git(repo, ...checkout);
    const headBefore = git(repo, "rev-parse", "--abbrev-ref", "HEAD");

    const { fullRun, target } = await landAndFollow(repo, "b.txt");

    const [task] = await listTasks(repo);
    expect(target).toBe("main");
    expect(fullRun!.fixTask?.id).toBe(task!.id);
    expect(task!.start).toContain('"branch":"main"');
    expect(git(repo, "rev-parse", task!.branch)).toBe(git(repo, "rev-parse", "main"));
    expect(git(repo, "rev-parse", "--abbrev-ref", "HEAD")).toBe(headBefore);
  },
  TEST_TIMEOUT_MS,
);

test(
  "a fix task that cannot start leaves the full run failed and the landing ok",
  async () => {
    // The gate takes the factory's models away: no task can start from then on.
    const repo = await repoWith(`merge_gates: [${shell(`rm -f ${modelsPath()}; exit 1`)}]`);

    const view = await landAndFollow(repo, "b.txt");

    expect(view.state).toBe("landed");
    expect(view.fullRun).toMatchObject({ state: "failed", fixTask: null });
  },
  TEST_TIMEOUT_MS,
);

const runsWithoutFixTask: [string, () => string, "passed" | "error"][] = [
  ["a passed run", () => `merge_gates: [${shell("exit 0")}]`, "passed"],
  ["a flaky run", () => `merge_gates: [${shell(`test -f ${caseDir}/ran || { touch ${caseDir}/ran; exit 1; }`)}]`, "passed"],
  ["a gate whose environment is broken", () => `merge_gates: [${shell("exit 75")}]`, "error"],
  ["a worktree whose hook fails", () => `hooks: {after_create: [${shell('case "$PWD" in *proof-*) exit 1;; esac')}]}\nmerge_gates: [${shell("exit 0")}]`, "error"],
];

test.each(runsWithoutFixTask)(
  "%s starts no fix task",
  async (_case, factoryYaml, state) => {
    const repo = await repoWith(factoryYaml());

    const { fullRun } = await landAndFollow(repo, "b.txt");

    expect(fullRun).toMatchObject({ state, fixTask: null });
    expect(fullRun!.failing === null).toBe(state === "passed");
    expect(await listTasks(repo)).toEqual([]);
  },
  TEST_TIMEOUT_MS,
);
