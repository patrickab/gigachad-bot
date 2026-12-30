/**
 * The full run after a landing, with a real gate proof. One case lands through the actions a client
 * calls and the detached land runner; the others follow the full run of a commit put on the target (`followLanded`).
 */
import { expect, test } from "bun:test";
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import type { WorkspaceView } from "../answers.ts";
import { callAction } from "../actions/namespaces.ts";
import { modelsPath } from "../base/models.ts";
import { failingLogPath } from "../central-worktree/central.ts";
import { recordProof } from "../central-worktree/central-test-kit.ts";
import { git, until } from "../base/base-test-kit.ts";
import { caseDir, useCoreFixture } from "../task/core-test-kit.ts";
import { registeredRepo } from "../actions/actions-test-kit.ts";
import { isCommitTitle } from "../task/commitmsg.ts";
import { listTasks, taskStart } from "../task/tasks.ts";
import { useFakePiModels, useInProcessAgents } from "../wave/in-process-agents-test-kit.ts";
import { useInProcessRunners } from "./runner-test-kit.ts";
import { landWithFullRun } from "./workspace-full-run.ts";
import { findWorkspace, updateWorkspace } from "./workspaces.ts";

const agents = useInProcessAgents();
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

/**
 * The view of a new workspace once the full run of its landing ended; the landing is a stand-in: an empty commit on main,
 * recorded as landed. `beforeRun` gets that commit before its full run starts.
 */
async function followLanded(repo: string, beforeRun: (commit: string) => Promise<unknown> = async () => {}): Promise<WorkspaceView> {
  const { id } = await callAction("workspaces.open", { repo, title: "add b" });
  const commit = git(repo, "commit-tree", "main^{tree}", "-p", "main", "-m", "Add b");
  const land = async () => {
    git(repo, "update-ref", "refs/heads/main", commit);
    await beforeRun(commit);
    await updateWorkspace(id, (record) => ({ ...record, state: "landed", lastLand: { ok: true, commit } }));
  };
  await landWithFullRun(id, land, process.env);
  const view = await callAction("workspaces.get", { id });
  expect(view.lastLand).toEqual({ ok: true, commit });
  return view;
}

/** Lands a new workspace adding `file`; its view once the full run ended. No view may say `landed` before it names its run. */
async function landAndFollow(repo: string, file: string): Promise<WorkspaceView> {
  const { id, path } = await callAction("workspaces.open", { repo, title: `add ${file}` });
  // Without a stored message the landing would be refused.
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

    const first = await followLanded(repo);

    const [task, ...others] = await listTasks(repo);
    expect(others).toEqual([]);
    expect(first.fullRun).toMatchObject({ state: "failed", failing: "sh -c echo rerun: only-this; exit 1", fixTask: { id: task!.id, title: task!.title } });
    expect(isCommitTitle(task!.title)).toBe(false);
    const landedCommit = git(repo, "rev-parse", "main");
    expect(task).toMatchObject({ wave: null, origin: null });
    expect(git(repo, "rev-parse", task!.branch)).toBe(landedCommit);
    const start = await taskStart(task!);
    for (const fact of [landedCommit, "rerun: only-this", failingLogPath(first.fullRun!.proof!)]) expect(start).toContain(fact);

    const second = await followLanded(repo);

    expect(second.fullRun).toMatchObject({ state: "failed", fixTask: first.fullRun!.fixTask });
    expect(second.fullRun!.proof).not.toBe(first.fullRun!.proof);
    expect(await listTasks(repo)).toHaveLength(1);

    await callAction("tasks.cancel", { id: task!.id });
    const third = await followLanded(repo);
    expect(third.fullRun!.fixTask).not.toBeNull();
    expect(third.fullRun!.fixTask!.id).not.toBe(task!.id);
  },
  TEST_TIMEOUT_MS,
);

test.each([
  // The one real landing, with the real runners: a detached land process that starts a real fix task.
  { head: "another branch", checkout: ["checkout", "-q", "-b", "other"], isRealLanding: true },
  { head: "a detached HEAD", checkout: ["checkout", "-q", "--detach"], isRealLanding: false },
])(
  "the fix task targets the landed branch while the primary checkout has $head, which stays checked out",
  async ({ checkout, isRealLanding }) => {
    const repo = await repoWith(`merge_gates: [${shell("exit 1")}]`);
    if (isRealLanding) {
      runners.isolated();
      agents.isolated();
      useFakePiModels(repo);
    }
    // The default branch stays main whatever is checked out.
    git(repo, "update-ref", "refs/remotes/origin/main", "main");
    git(repo, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main");
    git(repo, ...checkout);
    const headBefore = git(repo, "rev-parse", "--abbrev-ref", "HEAD");

    const { fullRun, target } = isRealLanding ? await landAndFollow(repo, "b.txt") : await followLanded(repo);

    const [task] = await listTasks(repo);
    expect(target).toBe("main");
    expect(fullRun!.fixTask?.id).toBe(task!.id);
    expect(await taskStart(task!)).toContain('"branch":"main"');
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

    const view = await followLanded(repo);

    expect(view.state).toBe("landed");
    expect(view.fullRun).toMatchObject({ state: "failed", fixTask: null });
  },
  TEST_TIMEOUT_MS,
);

test(
  "a landed commit recorded red gets a run of its own, whose result counts",
  async () => {
    const repo = await repoWith(`merge_gates: [${shell("exit 0")}]`);

    const { fullRun } = await followLanded(repo, (commit) => recordProof(repo, commit, "gate"));

    expect(fullRun).toMatchObject({ state: "passed", fixTask: null });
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

    const { fullRun } = await followLanded(repo);

    expect(fullRun).toMatchObject({ state, fixTask: null });
    expect(fullRun!.failing === null).toBe(state === "passed");
    expect(await listTasks(repo)).toEqual([]);
  },
  TEST_TIMEOUT_MS,
);
