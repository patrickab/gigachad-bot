import { expect, test } from "bun:test";
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import type { WorkspaceView } from "../answers.ts";
import { callAction } from "../actions/namespaces.ts";
import { registerRepo } from "../base/settings.ts";
import { acquireSlot, lookPiSlots } from "../pool/pi-slots.ts";
import { saveDeadTaskWork } from "../task/merge.ts";
import { git, makeRepo, useCoreFixture } from "../task/core-test-kit.ts";
import { findWorkspace, updateWorkspace, workspaceView, type FullRun, type WorkspaceRecord } from "./workspaces.ts";

useCoreFixture();

const DAY_MS = 24 * 60 * 60 * 1000;
const DEFAULT_IDLE_DAYS = 7;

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

  expect(workspace).toMatchObject({ repo, owner: "thread-1", target: "main", state: "open", base: mainTip, behind: 0, conflict: null, lastLand: null, review: null, cost: 0 });
  expect(git(workspace.path!, "rev-parse", "--abbrev-ref", "HEAD")).toBe(workspace.branch);
  expect(git(workspace.path!, "rev-parse", "HEAD")).toBe(mainTip);
  expect(await slotOwners()).toEqual([workspace.id]);
});

test("open with every pi-slot held fails as busy and leaves no branch behind", async () => {
  process.env.FACTORY_PI_SLOTS = "1";
  const repo = await registeredRepo();
  const lease = await acquireSlot({ repo, checkout: { commit: git(repo, "rev-parse", "HEAD") }, owner: { kind: "task", id: "t1" }, stop: () => false, saveDeadHolderWork: saveDeadTaskWork });

  await expect(open(repo)).rejects.toMatchObject({ code: "busy" });

  expect(git(repo, "branch", "--list", "workspace-*")).toBe("");
  expect((await callAction("workspaces.list", {})).workspaces).toEqual([]);
  await lease!.release();
});

test("release commits open work to the kept branch, frees the slot, and a second release answers the same", async () => {
  const repo = await registeredRepo();
  const workspace = await open(repo);
  writeFileSync(join(workspace.path!, "work.txt"), "work\n");

  const released = await callAction("workspaces.release", { id: workspace.id });

  expect(released).toMatchObject({ state: "released", path: null, releasesAt: null });
  expect(git(repo, "show", `${workspace.branch}:work.txt`)).toBe("work");
  expect(await slotOwners()).toEqual([null]);
  const { lastActiveAt: _first, ...releasedRest } = released;
  const { lastActiveAt: _second, ...againRest } = await callAction("workspaces.release", { id: workspace.id });
  expect(againRest).toEqual(releasedRest);
});

test("release of a workspace without work deletes its branch: the target holds it all", async () => {
  const repo = await registeredRepo();
  const workspace = await open(repo);

  await callAction("workspaces.release", { id: workspace.id });

  expect(branchExists(repo, workspace.branch)).toBe(false);
});

test.each(["workspaces.open", "workspaces.list"] as const)("a workspace idle longer than workspaceIdleDays is released at the next %s, its open work committed", async (trigger) => {
  const repo = await registeredRepo();
  const idle = await open(repo);
  const active = await open(repo);
  writeFileSync(join(idle.path!, "work.txt"), "work\n");
  const longAgo = new Date(Date.now() - (DEFAULT_IDLE_DAYS + 1) * DAY_MS).toISOString();
  await updateWorkspace(idle.id, (record) => ({ ...record, lastActiveAt: longAgo }));

  if (trigger === "workspaces.open") await open(repo);
  else await callAction("workspaces.list", {});

  expect((await findWorkspace(idle.id)).state).toBe("released");
  expect((await findWorkspace(active.id)).state).toBe("open");
  expect(git(repo, "show", `${idle.branch}:work.txt`)).toBe("work");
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
