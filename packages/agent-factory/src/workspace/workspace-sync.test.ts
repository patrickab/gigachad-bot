/**
 * The syncs of a workspace against throwaway repos: `workspaces.sync` through the action, the one between two steps and
 * the run of a moved target. What lands in the worktree, the conflict they record and clear, a tip that is not green (a
 * real proof of a failing merge gate) and a released workspace.
 */
import { expect, test } from "bun:test";
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { WorkspaceView } from "../answers.ts";
import { callAction } from "../actions/namespaces.ts";
import { registerRepo } from "../base/home.ts";
import { git, until } from "../base/base-test-kit.ts";
import { makeRepo, useCoreFixture } from "../task/core-test-kit.ts";
import { proofsOfCommit, proofView, targetGate } from "../central-worktree/central.ts";
import { syncMovedTarget } from "./target-moved-runner.ts";
import { syncAtStep } from "./workspace-sync.ts";
import { announceSession, beginTurn, endTurn, workspaceOfRoot } from "./workspace-turns.ts";

useCoreFixture();

async function openWorkspace(): Promise<{ repo: string; workspace: WorkspaceView; path: string }> {
  const repo = makeRepo();
  await registerRepo(repo);
  const workspace = await callAction("workspaces.open", { repo, title: "fix the form" });
  return { repo, workspace, path: workspace.path! };
}

/** Commits `files` on the primary checkout's `main`; the new tip. */
function commitOnTarget(repo: string, files: Record<string, string>): string {
  for (const [file, text] of Object.entries(files)) writeFileSync(join(repo, file), text);
  git(repo, "add", "-A");
  git(repo, "commit", "--quiet", "-m", "target edit");
  return git(repo, "rev-parse", "main");
}

const sync = (id: string) => callAction("workspaces.sync", { id });
const view = (id: string) => callAction("workspaces.get", { id });

test("a green target commit merges into the worktree, its uncommitted work kept, base and behind moving", async () => {
  const { repo, workspace, path } = await openWorkspace();
  writeFileSync(join(path, "work.txt"), "work\n");
  const tip = commitOnTarget(repo, { "b.txt": "b\n" });
  expect((await view(workspace.id)).behind).toBe(1);

  const answer = await sync(workspace.id);

  expect(answer).toEqual({ merged: 1, base: tip, conflict: null, reinstalled: [] });
  expect(await view(workspace.id)).toMatchObject({ state: "open", base: tip, behind: 0 });
  expect(readFileSync(join(path, "b.txt"), "utf8")).toBe("b\n");
  expect(readFileSync(join(path, "work.txt"), "utf8")).toBe("work\n");
});

test("a file both sides changed holds markers and sets the conflict, which a sync after the markers are gone clears", async () => {
  const { repo, workspace, path } = await openWorkspace();
  writeFileSync(join(path, "a.txt"), "workspace a\n");
  commitOnTarget(repo, { "a.txt": "target a\n" });

  const conflicted = await sync(workspace.id);

  expect(conflicted.conflict).toEqual({ files: ["a.txt"], target: "main", since: git(repo, "rev-parse", "main") });
  expect(readFileSync(join(path, "a.txt"), "utf8")).toContain("<<<<<<<");
  expect((await view(workspace.id)).state).toBe("conflict");

  writeFileSync(join(path, "a.txt"), "both a\n");
  const resolved = await sync(workspace.id);

  expect(resolved).toMatchObject({ merged: 0, conflict: null });
  expect(await view(workspace.id)).toMatchObject({ state: "open", conflict: null });
});

test("a branch whose own commits conflict with the target is reported in conflict without markers, its worktree untouched", async () => {
  const { repo, workspace, path } = await openWorkspace();
  writeFileSync(join(path, "a.txt"), "workspace a\n");
  git(path, "commit", "--quiet", "-am", "workspace edit");
  const head = git(path, "rev-parse", "HEAD");
  commitOnTarget(repo, { "a.txt": "target a\n" });

  const answer = await sync(workspace.id);

  expect(answer).toMatchObject({ merged: 0, conflict: { files: ["a.txt"], target: "main" } });
  expect(await view(workspace.id)).toMatchObject({ state: "conflict", conflict: { files: ["a.txt"] } });
  expect(git(path, "rev-parse", "HEAD")).toBe(head);
  expect(readFileSync(join(path, "a.txt"), "utf8")).toBe("workspace a\n");
});

test("a target tip that is not green merges nothing", async () => {
  const { repo, workspace, path } = await openWorkspace();
  const head = git(path, "rev-parse", "HEAD");
  const tip = commitOnTarget(repo, { "factory.yaml": 'merge_gates:\n  - [sh, -c, "exit 1"]\n' });

  const whileProven = await sync(workspace.id);
  const gate = await targetGate(repo, "main", tip, null, process.env);
  if (gate.state === "green") throw new Error("expected the tip's proof to run or fail");
  await until(async () => (await proofView(gate.proof)).state === "failing", 60_000);
  const afterFailing = await sync(workspace.id);

  expect([whileProven.merged, afterFailing.merged]).toEqual([0, 0]);
  expect(git(path, "rev-parse", "HEAD")).toBe(head);
  expect((await view(workspace.id)).behind).toBe(1);
});

test("a sandbox's sync of an unproven target tip merges nothing and starts no proof; a normal one starts it", async () => {
  const { repo, workspace } = await openWorkspace();
  const tip = commitOnTarget(repo, { "factory.yaml": 'merge_gates:\n  - ["true"]\n' });

  process.env.FACTORY_SANDBOX_ENV = "MEMORY_STORE_ROOT";
  expect((await sync(workspace.id)).merged).toBe(0);
  await callAction("workspaces.list", { repo });
  expect(await proofsOfCommit(repo, tip)).toEqual([]);

  delete process.env.FACTORY_SANDBOX_ENV;
  await sync(workspace.id);
  expect(await proofsOfCommit(repo, tip)).toHaveLength(1);
  await until(async () => (await proofsOfCommit(repo, tip))[0].state === "passed", 60_000);
});

test("a sync between two steps merges only a green tip of the target", async () => {
  const { repo, workspace, path } = await openWorkspace();
  await beginTurn(workspace.id, "session");
  const head = git(path, "rev-parse", "HEAD");
  const red = commitOnTarget(repo, { "factory.yaml": 'merge_gates:\n  - ["false"]\n' });

  await syncAtStep(workspace.id, "session", process.env);
  await until(async () => (await proofsOfCommit(repo, red))[0]?.state === "failing", 60_000);
  await syncAtStep(workspace.id, "session", process.env);
  expect(git(path, "rev-parse", "HEAD")).toBe(head);

  const green = commitOnTarget(repo, { "factory.yaml": "gates: []\n" });
  await syncAtStep(workspace.id, "session", process.env);
  expect(git(path, "merge-base", "HEAD", "main")).toBe(green);
});

test("the run of a moved target leaves a workspace in a turn alone; at rest it records the conflict, told to nobody yet", async () => {
  const { repo, workspace, path } = await openWorkspace();
  await announceSession((await workspaceOfRoot(path))!);
  await beginTurn(workspace.id, "session");
  writeFileSync(join(path, "a.txt"), "workspace a\n");
  const since = commitOnTarget(repo, { "a.txt": "target a\n" });

  await syncMovedTarget(repo, "main");
  expect(readFileSync(join(path, "a.txt"), "utf8")).toBe("workspace a\n");
  expect(await view(workspace.id)).toMatchObject({ state: "open", conflict: null });

  await endTurn(workspace.id, "session");
  await syncMovedTarget(repo, "main");
  expect(readFileSync(join(path, "a.txt"), "utf8")).toContain("<<<<<<<");
  const { state, conflict } = await view(workspace.id);
  expect(state).toBe("conflict");
  expect(conflict).toEqual({ files: ["a.txt"], target: "main", since });
});

test("a released workspace is refused", async () => {
  const { workspace } = await openWorkspace();
  await callAction("workspaces.release", { id: workspace.id });

  await expect(sync(workspace.id)).rejects.toMatchObject({ code: "refused" });
});
