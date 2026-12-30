import { expect, test } from "bun:test";
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { WORKSPACE_ACTIONS, type WorkspaceActionName, type WorkspaceView } from "../answers.ts";
import { callAction } from "../actions/namespaces.ts";
import { lockHeld } from "../base/lock.ts";
import { registerRepo } from "../base/home.ts";
import { acquireSlot, lookPiSlots, unpinSlot } from "../pool/pi-slots.ts";
import { saveDeadTaskWork } from "../task/prepare-branch.ts";
import { git, until } from "../base/base-test-kit.ts";
import { makeRepo, setMachine, useCoreFixture } from "../task/core-test-kit.ts";
import { landJob } from "./workspace-land.ts";
import { workspaceOfRoot } from "./workspace-turns.ts";
import { findWorkspace, releaseLanded, updateWorkspace, workspacesDir, workspaceTargets, workspaceView, type FullRun, type WorkspaceRecord } from "./workspaces.ts";

useCoreFixture();


async function registeredRepo(): Promise<string> {
  const repo = makeRepo();
  await registerRepo(repo);
  return repo;
}

function open(repo: string, owner?: string): Promise<WorkspaceView> {
  return callAction("workspaces.open", { repo, title: "fix the form", owner });
}

const branchExists = (repo: string, branch: string): boolean => git(repo, "branch", "--list", branch) !== "";
const slotOwners = async (): Promise<(string | null)[]> => (await lookPiSlots()).slots.map(({ owner }) => owner?.id ?? null);

test("open gives a workspace in state open whose path is a worktree on a branch forked from the default branch", async () => {
  const repo = await registeredRepo();
  const mainTip = git(repo, "rev-parse", "main");

  const workspace = await open(repo, "thread-1");

  expect(workspace).toMatchObject({ repo, owner: "thread-1", target: "main", state: "open", base: mainTip, startCommit: mainTip, behind: 0, conflict: null, lastLand: null, review: null, cost: 0 });
  expect(git(workspace.path!, "rev-parse", "--abbrev-ref", "HEAD")).toBe(workspace.branch);
  expect(git(workspace.path!, "rev-parse", "HEAD")).toBe(mainTip);
  expect(await slotOwners()).toEqual([workspace.id]);
});

test("a workspace opens on a picked target; targets lists the branches that can be one, the checkout's own as current", async () => {
  const repo = await registeredRepo();
  git(repo, "branch", "other");
  git(repo, "switch", "-qc", "feature");
  writeFileSync(join(repo, "feature.txt"), "feature\n");
  git(repo, "add", "-A");
  git(repo, "commit", "-qm", "feat: feature");
  git(repo, "branch", "unready");
  git(repo, "switch", "-q", "unready");
  git(repo, "rm", "-q", "factory.yaml");
  git(repo, "commit", "-qm", "chore: no factory");
  expect((await callAction("workspaces.targets", { repo })).current).toBe("main");
  git(repo, "switch", "-q", "feature");

  const workspace = await callAction("workspaces.open", { repo, title: "on feature", target: "feature" });

  expect(workspace).toMatchObject({ target: "feature", base: git(repo, "rev-parse", "feature") });
  const { current, branches } = await callAction("workspaces.targets", { repo });
  expect(current).toBe("feature");
  expect(branches[0]).toBe("feature");
  expect([...branches].sort()).toEqual(["feature", "main", "other"]);
});

test("targets answers exactly the branches whose tip holds the file factory.yaml, the last committed first", async () => {
  const repo = makeRepo(false);
  await registerRepo(repo);
  expect(await workspaceTargets(repo)).toEqual({ current: null, branches: [], noWorktree: "unconfigured" });
  const commitOn = (branch: string, file: string, day: number) => {
    git(repo, "switch", "-qc", branch, "main");
    mkdirSync(dirname(join(repo, file)), { recursive: true });
    writeFileSync(join(repo, file), "gates: []\n");
    git(repo, "add", "-A");
    process.env.GIT_COMMITTER_DATE = `2040-01-0${day}T00:00:00Z`;
    git(repo, "commit", "-qm", branch);
  };
  commitOn("plain", "factory.yaml", 1);
  commitOn("directory", "factory.yaml/inner.txt", 2);
  commitOn("feature/slash", "factory.yaml", 3);
  commitOn("without", "other.txt", 4);
  commitOn("größe-\"it's\"-%(x)-$HOME", "factory.yaml", 5);

  const { branches } = await workspaceTargets(repo);

  expect(branches).toEqual(["größe-\"it's\"-%(x)-$HOME", "feature/slash", "plain"]);
});

test("targets of a repository without branches are none", async () => {
  const repo = makeRepo();
  await registerRepo(repo);
  git(repo, "switch", "-q", "--detach");
  git(repo, "branch", "-qD", "main");

  expect(await workspaceTargets(repo)).toEqual({ current: null, branches: [], noWorktree: "unconfigured" });
});

test("a target branch deleted meanwhile leaves the workspace readable, unlandable and releasable", async () => {
  const repo = await registeredRepo();
  git(repo, "branch", "feature");
  const { id, path, branch } = await callAction("workspaces.open", { repo, title: "on feature", target: "feature" });
  const healthy = await open(repo);
  writeFileSync(join(path!, "work.txt"), "work\n");
  git(repo, "branch", "-D", "feature");

  expect(await callAction("workspaces.get", { id })).toMatchObject({ state: "open", base: "", behind: 0 });
  expect((await callAction("workspaces.list", { repo })).workspaces.map((each) => each.id)).toEqual([id, healthy.id]);
  expect(await callAction("workspaces.sync", { id })).toMatchObject({ merged: 0, base: "", conflict: null });
  const gone = { code: "refused", message: expect.stringContaining("target branch feature") };
  await expect(callAction("workspaces.land", { id })).rejects.toMatchObject(gone);
  await expect(callAction("workspaces.review", { id })).rejects.toMatchObject(gone);
  expect(await callAction("workspaces.get", { id })).toMatchObject({ state: "open" });

  const released = await callAction("workspaces.release", { id });
  expect(released).toMatchObject({ state: "released", path: null });
  expect(released).not.toHaveProperty("releasedTip");
  expect(git(repo, "show", `${branch}:work.txt`)).toBe("work");
  expect(await slotOwners()).not.toContain(id);
});

test("a target whose history was rewritten leaves the list readable; only its workspace refuses to sync, land and review", async () => {
  const repo = await registeredRepo();
  git(repo, "branch", "feature");
  const { id, path, branch } = await callAction("workspaces.open", { repo, title: "on feature", target: "feature" });
  const healthy = await open(repo);
  writeFileSync(join(path!, "work.txt"), "work\n");
  git(repo, "update-ref", "refs/heads/feature", git(repo, "commit-tree", "-m", "squashed", "feature^{tree}"));

  const { workspaces } = await callAction("workspaces.list", { repo });
  expect(workspaces.map((each) => [each.id, each.base === "", each.behind])).toEqual([[id, true, 1], [healthy.id, false, 0]]);
  const unrelated = { code: "refused", message: expect.stringContaining(path!), detail: { unrelatedHistory: true } };
  await expect(callAction("workspaces.sync", { id })).rejects.toMatchObject(unrelated);
  await expect(callAction("workspaces.land", { id })).rejects.toMatchObject(unrelated);
  await expect(callAction("workspaces.review", { id })).rejects.toMatchObject(unrelated);

  expect(await callAction("workspaces.release", { id })).toMatchObject({ state: "released", path: null });
  expect(git(repo, "show", `${branch}:work.txt`)).toBe("work");
});

test("open with every pi-slot held fails as busy and leaves no branch behind", async () => {
  setMachine({ agentSlots: 1 });
  const repo = await registeredRepo();
  const lease = await acquireSlot({ repo, checkout: { commit: git(repo, "rev-parse", "HEAD") }, owner: { kind: "task", id: "t1" }, stop: () => false, saveDeadHolderWork: saveDeadTaskWork });

  await expect(open(repo)).rejects.toMatchObject({ code: "busy" });

  expect(git(repo, "branch", "--list", "workspace-*")).toBe("");
  expect((await callAction("workspaces.list", {})).workspaces).toEqual([]);
  await lease!.release();
});

test("a released workspace is gone on with on its own branch; a second one forks from it, and an open one cannot be named", async () => {
  const repo = await registeredRepo();
  const first = await open(repo);
  await expect(callAction("workspaces.open", { repo, title: "again", from: first.id })).rejects.toMatchObject({ code: "refused" });
  writeFileSync(join(first.path!, "work.txt"), "work\n");
  await callAction("workspaces.commitMessage", { id: first.id, message: "fix: the form" });
  await callAction("workspaces.release", { id: first.id });
  git(repo, "commit", "--quiet", "--allow-empty", "-m", "the target moved");

  const again = await callAction("workspaces.open", { repo, title: "again", from: first.id });
  const forked = await callAction("workspaces.open", { repo, title: "again", from: first.id });

  expect(again).toMatchObject({ state: "open", branch: first.branch, commitMessage: "fix: the form", startCommit: first.startCommit });
  expect(forked.startCommit).toBe(first.startCommit);
  expect(forked.branch).not.toBe(first.branch);
  for (const { path } of [again, forked]) expect(git(path!, "show", "HEAD:work.txt")).toBe("work");
});

test("a released workspace whose branch another one renamed goes on from its work, not from the target", async () => {
  const repo = await registeredRepo();
  const first = await open(repo);
  writeFileSync(join(first.path!, "work.txt"), "work\n");
  await callAction("workspaces.release", { id: first.id });
  const again = await callAction("workspaces.open", { repo, title: "again", from: first.id });
  await callAction("workspaces.rename", { id: again.id, branch: "better-name" });

  const forked = await callAction("workspaces.open", { repo, title: "fork", from: first.id });

  expect(git(forked.path!, "show", "HEAD:work.txt")).toBe("work");
});

test("a released workspace whose branch is gone goes on from the target, and a failed open keeps an existing branch", async () => {
  const repo = await registeredRepo();
  const empty = await open(repo);
  await callAction("workspaces.release", { id: empty.id });
  expect(branchExists(repo, empty.branch)).toBe(false);
  const fresh = await callAction("workspaces.open", { repo, title: "again", from: empty.id });
  expect(git(fresh.path!, "rev-parse", "HEAD")).toBe(git(repo, "rev-parse", "main"));
  writeFileSync(join(fresh.path!, "work.txt"), "work\n");
  await callAction("workspaces.release", { id: fresh.id });
  setMachine({ agentSlots: 1 });
  await open(repo);

  await expect(callAction("workspaces.open", { repo, title: "again", from: fresh.id })).rejects.toMatchObject({ code: "busy" });
  expect(git(repo, "show", `${fresh.branch}:work.txt`)).toBe("work");
});

test("release commits open work to the kept branch, frees the slot, and a second release answers the same", async () => {
  const repo = await registeredRepo();
  const workspace = await open(repo);
  writeFileSync(join(workspace.path!, "work.txt"), "work\n");

  const released = await callAction("workspaces.release", { id: workspace.id });

  expect(released).toMatchObject({ state: "released", path: null });
  expect(git(repo, "show", `${workspace.branch}:work.txt`)).toBe("work");
  expect(await slotOwners()).toEqual([null]);
  expect(await callAction("workspaces.release", { id: workspace.id })).toEqual(released);
});

test("an idle workspace stays open however old it is", async () => {
  const repo = await registeredRepo();
  const idle = await open(repo);
  await updateWorkspace(idle.id, (record) => ({ ...record, createdAt: "2020-01-01T00:00:00.000Z" }));

  await open(repo);
  await callAction("workspaces.list", {});

  expect(await findWorkspace(idle.id)).toMatchObject({ state: "open", path: idle.path });
});

test("get leaves a resting workspace's record file untouched and resumes an interrupted landing", async () => {
  const repo = await registeredRepo();
  const [resting, landing] = [await open(repo), await open(repo)];
  const recordFile = join(workspacesDir(), `${resting.id}.json`);
  // Every write replaces the file, so an untouched one keeps its inode.
  const fileState = () => ({ text: readFileSync(recordFile, "utf8"), inode: statSync(recordFile).ino });
  const before = fileState();
  await updateWorkspace(landing.id, (record) => ({ ...record, state: "landing" }));

  await callAction("workspaces.get", { id: resting.id });
  await callAction("workspaces.get", { id: landing.id });

  expect(fileState()).toEqual(before);
  const { lock, log } = landJob.files(landing.id);
  expect(existsSync(log)).toBe(true);
  await until(async () => !(await lockHeld(lock)));
  expect(await findWorkspace(landing.id)).toMatchObject({ state: "open", lastLand: { ok: false, reason: "empty" } });
});

test("a folder belongs to the workspace that still works in it, not to a landed one whose release was cut short", async () => {
  const repo = await registeredRepo();
  const [first, second] = [await open(repo), await open(repo)];
  const path = first.path!;
  // Each record is the landed one once and both are written in the same order: the order of the folder's files decides nothing.
  for (const [landed, working] of [[first, second], [second, first]] as const) {
    for (const { id } of [first, second]) {
      await updateWorkspace(id, (record) => ({ ...record, path, state: id === landed.id ? "landed" : "open" }));
    }
    expect((await workspaceOfRoot(path))?.id).toBe(working.id);
  }

  for (const { id } of [first, second]) await updateWorkspace(id, (record) => ({ ...record, state: "landed" }));
  expect(await workspaceOfRoot(path)).toMatchObject({ state: "landed", path });
});

test("a folder belongs to the workspace its slot is pinned to, not to one still landing whose release was cut short after the unpin", async () => {
  const repo = await registeredRepo();
  const [first, second] = [await open(repo), await open(repo)];
  // Each record is the stale one once and both are written in the same order: the order of the folder's files decides nothing.
  for (const [stale, working] of [[first, second], [second, first]] as const) {
    for (const { id } of [first, second]) {
      await updateWorkspace(id, (record) => ({ ...record, path: working.path, state: id === stale.id ? "landing" : "open" }));
    }
    expect((await workspaceOfRoot(working.path!))?.id).toBe(working.id);
  }
});

test("releasing a landed workspace whose folder another one took since commits nothing of the other's work", async () => {
  const repo = await registeredRepo();
  const landed = await open(repo);
  const working = await open(repo);
  await unpinSlot({ kind: "workspace", id: landed.id });
  await updateWorkspace(landed.id, (record) => ({ ...record, path: working.path, state: "landed", lastLand: { ok: true, commit: git(repo, "rev-parse", "main") } }));
  writeFileSync(join(working.path!, "work.txt"), "work\n");

  const released = await callAction("workspaces.release", { id: landed.id });

  expect(released.lastLand).not.toHaveProperty("detail");
  expect(git(repo, "branch", "--list", landed.branch)).toBe("");
  expect(git(working.path!, "status", "--porcelain")).toBe("?? work.txt");
});

test("list leaves released workspaces out and narrows by owner", async () => {
  const repo = await registeredRepo();
  const mine = await open(repo, "thread-1");
  const other = await open(repo, "thread-2");
  const released = await open(repo, "thread-1");
  await callAction("workspaces.release", { id: released.id });

  const listed = (filter: { owner?: string }) => callAction("workspaces.list", filter).then((answer) => answer.workspaces.map((workspace) => workspace.id).sort());

  expect(await listed({})).toEqual([mine.id, other.id].sort());
  expect(await listed({ owner: "thread-1" })).toEqual([mine.id]);
});

test("commitMessage refuses a message with an ID of the factory and takes the words wave and plan", async () => {
  const { id } = await open(await registeredRepo());
  const store = (message: string) => callAction("workspaces.commitMessage", { id, message });

  await expect(store("fix: keep the name\n\nServes specification-338.")).rejects.toMatchObject({ code: "invalid" });
  expect((await findWorkspace(id)).commitMessage).toBeUndefined();

  const message = "fix: show each wave of a plan\n\nA plan lists its waves in order.";
  expect((await store(message)).commitMessage).toBe(message);
});

test("commitMessage replaces an earlier message, refuses an empty title as invalid, and is refused on a landing and an ended workspace", async () => {
  const repo = await registeredRepo();
  const workspace = await open(repo);
  const store = (message: string) => callAction("workspaces.commitMessage", { id: workspace.id, message });
  expect(workspace).not.toHaveProperty("commitMessage");

  await store("First try");
  expect((await store("Keep the name\n\nThe form cleared it.")).commitMessage).toBe("Keep the name\n\nThe form cleared it.");

  await expect(store("\n\nonly a body")).rejects.toMatchObject({ code: "invalid" });
  await updateWorkspace(workspace.id, (record) => ({ ...record, state: "landing" }));
  await expect(store("Too late")).rejects.toMatchObject({ code: "refused" });
  await updateWorkspace(workspace.id, (record) => ({ ...record, state: "open" }));
  await callAction("workspaces.release", { id: workspace.id });
  await expect(store("Too late")).rejects.toMatchObject({ code: "refused" });
  expect((await findWorkspace(workspace.id)).commitMessage).toBe("Keep the name\n\nThe form cleared it.");
});

const BEFORE_LANDING: WorkspaceActionName[] = ["workspaces.sync", "workspaces.commitMessage", "workspaces.changelog", "workspaces.release"];

test.each<[WorkspaceRecord["state"], WorkspaceActionName[]]>([
  ["open", [...WORKSPACE_ACTIONS]],
  ["conflict", [...BEFORE_LANDING, "workspaces.land", "workspaces.rename"]],
  ["reviewing", BEFORE_LANDING],
  ["landing", []],
  ["landed", ["workspaces.release"]],
  ["released", ["workspaces.release"]],
])("the view of a workspace in state %s lists the actions it accepts, and every other one is refused", async (state, accepted) => {
  const { id } = await open(await registeredRepo());
  const isEnded = state === "landed" || state === "released";
  const record = await updateWorkspace(id, (current) => ({ ...current, state, ...(isEnded ? { path: null } : {}) }));
  const calls: Record<WorkspaceActionName, () => Promise<unknown>> = {
    "workspaces.sync": () => callAction("workspaces.sync", { id }),
    "workspaces.land": () => callAction("workspaces.land", { id }),
    "workspaces.review": () => callAction("workspaces.review", { id }),
    "workspaces.commitMessage": () => callAction("workspaces.commitMessage", { id, message: "Fix the form" }),
    "workspaces.changelog": () => callAction("workspaces.changelog", { id, text: "- The form works" }),
    "workspaces.rename": () => callAction("workspaces.rename", { id, branch: "fix/the-form" }),
    "workspaces.release": () => callAction("workspaces.release", { id }),
  };

  const { actions } = await workspaceView(record);

  expect([...actions].sort()).toEqual([...accepted].sort());
  for (const action of WORKSPACE_ACTIONS.filter((name) => !accepted.includes(name))) {
    await expect(calls[action]()).rejects.toMatchObject({ code: "refused" });
  }
  // A land and a review start a job: their own tests show that they are accepted. The release is the last of the others.
  for (const action of actions.filter((name) => name !== "workspaces.land" && name !== "workspaces.review")) {
    await updateWorkspace(id, (current) => ({ ...current, state }));
    await calls[action]();
  }
});

test("a stored record of an older release that holds lastActiveAt reads as active at its creation", async () => {
  const { id, createdAt } = await open(await registeredRepo());
  await updateWorkspace(id, (record) => ({ ...record, ...{ lastActiveAt: "2020-01-01T00:00:00.000Z" } }));

  expect(await callAction("workspaces.get", { id })).toMatchObject({ lastActiveAt: createdAt, releasesAt: null });
});

const RUNNING_FULL_RUN: FullRun = { proof: "9c1d2e3f-aaaa-4bbb-8ccc-dddddddddddd", state: "running", failing: null, fixTask: null };

test.each<[string, Partial<WorkspaceRecord>, FullRun["state"] | null]>([
  ["a landed record of an older release has none", { state: "landed" }, null],
  ["it is hidden while the workspace still lands", { state: "landing", fullRun: RUNNING_FULL_RUN }, null],
  ["a running one no runner follows is an error", { state: "landed", fullRun: RUNNING_FULL_RUN }, "error"],
])("full run: %s", async (_case, stored, state) => {
  const { id } = await open(await registeredRepo());
  const record = await updateWorkspace(id, (current) => ({ ...current, ...stored }));

  const { fullRun } = await workspaceView(record);

  expect(fullRun?.state ?? null).toBe(state);
});

test("rename moves the branch and its worktree to the new name; a taken or invalid name and a landing workspace are refused", async () => {
  const repo = await registeredRepo();
  const workspace = await open(repo);
  git(repo, "branch", "taken", "main");

  const renamed = await callAction("workspaces.rename", { id: workspace.id, branch: "fix/the-form" });

  expect(renamed.branch).toBe("fix/the-form");
  expect(git(workspace.path!, "rev-parse", "--abbrev-ref", "HEAD")).toBe("fix/the-form");
  expect(branchExists(repo, workspace.branch)).toBe(false);
  expect((await findWorkspace(workspace.id)).branch).toBe("fix/the-form");
  await expect(callAction("workspaces.rename", { id: workspace.id, branch: "taken" })).rejects.toMatchObject({ code: "refused" });
  await expect(callAction("workspaces.rename", { id: workspace.id, branch: "bad..name" })).rejects.toMatchObject({ code: "invalid" });
  await expect(callAction("workspaces.rename", { id: workspace.id, branch: "@{-1}" })).rejects.toMatchObject({ code: "invalid" });
  await updateWorkspace(workspace.id, (record) => ({ ...record, state: "landing" }));
  await expect(callAction("workspaces.rename", { id: workspace.id, branch: "other" })).rejects.toMatchObject({ code: "refused" });
});

test("a repository without a committed factory.yaml, or with worktree: false, gives its sessions no worktree and says why", async () => {
  const repo = await registeredRepo();
  const yaml = readFileSync(join(repo, "factory.yaml"), "utf8");
  writeFileSync(join(repo, "factory.yaml"), `${yaml}\nworktree: false\n`);
  expect((await workspaceTargets(repo)).noWorktree).toBeNull();
  git(repo, "commit", "-qam", "chore: no worktrees");

  expect(await workspaceTargets(repo)).toEqual({ current: null, branches: [], noWorktree: "off" });
  expect(await open(repo).catch((error) => error)).toMatchObject({ code: "refused", detail: { noWorktree: "off" } });

  git(repo, "rm", "-q", "factory.yaml");
  git(repo, "commit", "-qm", "chore: no factory");
  expect(await open(repo).catch((error) => error)).toMatchObject({ code: "refused", detail: { noWorktree: "unconfigured" } });
  expect((await lookPiSlots()).slots).toEqual([]);
});

test("work goes on in a worktree after worktrees were switched off: a landed workspace afresh from the target", async () => {
  const repo = await registeredRepo();
  const first = await open(repo);
  await callAction("workspaces.commitMessage", { id: first.id, message: "fix: the form" });
  const commit = git(repo, "rev-parse", "HEAD");
  await releaseLanded(first.id, commit);
  writeFileSync(join(repo, "factory.yaml"), `${readFileSync(join(repo, "factory.yaml"), "utf8")}\nworktree: false\n`);
  git(repo, "commit", "-qam", "chore: no worktrees");

  const next = await callAction("workspaces.open", { repo, title: "again", from: first.id });

  expect(next).toMatchObject({ state: "open", startCommit: git(repo, "rev-parse", "HEAD") });
  expect(next.branch).not.toBe(first.branch);
  expect(next.commitMessage ?? null).toBeNull();
});

test("a repository without a default branch sends its sessions to the main checkout", async () => {
  const repo = makeRepo();
  git(repo, "branch", "-m", "develop");
  await registerRepo(repo);
  expect(await open(repo).catch((error) => error)).toMatchObject({ code: "refused", detail: { noWorktree: "unconfigured" } });
});
