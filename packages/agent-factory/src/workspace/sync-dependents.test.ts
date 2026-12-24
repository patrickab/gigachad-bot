/**
 * Every worktree follows the branch it lands on: `syncDependents`, the step sync of a running turn and the runner a
 * passed proof starts, against throwaway repos. The repo has no `merge_gates` unless a test adds them: its tips are green.
 */
import { expect, spyOn, test } from "bun:test";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { WorkspaceView } from "../answers.ts";
import { callAction } from "../actions/namespaces.ts";
import { registerRepo } from "../base/settings.ts";
import { git, makeRepo, until, useCoreFixture } from "../task/core-test-kit.ts";
import * as syncFacts from "../plan/sync-facts.ts";
import * as slotFolder from "../pool/pi-slots-folder.ts";
import { useInProcessRunners } from "./runner-test-kit.ts";
import { syncDependents } from "./sync-dependents.ts";
import { proofsOfCommit } from "../wave/gates-prove.ts";
import { syncAtStep } from "./workspace-sync.ts";
import { announceSession, beginTurn, endTurn, workspaceOfRoot } from "./workspace-turns.ts";

const runners = useInProcessRunners();
useCoreFixture();

async function openOn(repo: string, target = "main", isAnnounced = true): Promise<{ id: string; path: string }> {
  const workspace: WorkspaceView = await callAction("workspaces.open", { repo, title: "work", target });
  const path = workspace.path!;
  const record = await workspaceOfRoot(path);
  if (isAnnounced) await announceSession(record!);
  return { id: workspace.id, path };
}

async function registeredRepo(): Promise<string> {
  const repo = makeRepo();
  await registerRepo(repo);
  return repo;
}

function commitTo(cwd: string, file: string, text: string): string {
  writeFileSync(join(cwd, file), text);
  git(cwd, "add", "-A");
  git(cwd, "commit", "--quiet", "-m", `edit ${file}`);
  return git(cwd, "rev-parse", "HEAD");
}

const holds = (path: string, file: string): boolean => existsSync(join(path, file));

test("a moved branch reaches the resting workspaces that land on it, whichever branch it is, and no others", async () => {
  const repo = await registeredRepo();
  git(repo, "branch", "feature");
  const onMain = await openOn(repo);
  const onFeature = await openOn(repo, "feature");
  git(repo, "checkout", "--quiet", "feature");
  commitTo(repo, "feature.txt", "feature\n");

  await syncDependents(repo, "feature", process.env);

  expect(holds(onFeature.path, "feature.txt")).toBe(true);
  expect(holds(onMain.path, "feature.txt")).toBe(false);
});

test("a workspace in a turn is not touched from outside: it syncs itself at its step", async () => {
  const repo = await registeredRepo();
  const { id, path } = await openOn(repo);
  await beginTurn(id, "session");
  commitTo(repo, "b.txt", "b\n");

  await syncDependents(repo, "main", process.env);
  expect(holds(path, "b.txt")).toBe(false);

  expect(await syncAtStep(id, "session", process.env)).toBeNull();
  expect(holds(path, "b.txt")).toBe(true);
});

test("another session's turn in the same worktree holds the step sync back until it ends", async () => {
  const repo = await registeredRepo();
  const { id, path } = await openOn(repo);
  await beginTurn(id, "session");
  await beginTurn(id, "fork");
  commitTo(repo, "b.txt", "b\n");

  await syncAtStep(id, "session", process.env);
  expect(holds(path, "b.txt")).toBe(false);

  await endTurn(id, "fork");
  await syncAtStep(id, "session", process.env);
  expect(holds(path, "b.txt")).toBe(true);
});

test("a workspace whose agent announces no turns is left to its host", async () => {
  const repo = await registeredRepo();
  const { path } = await openOn(repo, "main", false);
  commitTo(repo, "b.txt", "b\n");

  await syncDependents(repo, "main", process.env);

  expect(holds(path, "b.txt")).toBe(false);
});

test("a conflict is told to the running agent once, and cleared once it is resolved", async () => {
  const repo = await registeredRepo();
  const { id, path } = await openOn(repo);
  await beginTurn(id, "session");
  writeFileSync(join(path, "a.txt"), "workspace a\n");
  commitTo(repo, "a.txt", "target a\n");

  const told = await syncAtStep(id, "session", process.env);
  expect(told?.isConflict).toBe(true);
  expect(told?.text).toContain("`a.txt`");
  expect(await syncAtStep(id, "session", process.env)).toBeNull();

  commitTo(path, "a.txt", "both a\n");
  expect(await syncAtStep(id, "session", process.env)).toBeNull();
  expect(await callAction("workspaces.get", { id })).toMatchObject({ state: "open", conflict: null, behind: 0 });
});

function commitFiles(cwd: string, files: string[], text: string): void {
  for (const file of files) writeFileSync(join(cwd, file), text);
  git(cwd, "add", "-A");
  git(cwd, "commit", "--quiet", "-m", `edit ${files.join(" ")}`);
}

test("conflicting open work is told once while its files are resolved one step at a time", async () => {
  const repo = await registeredRepo();
  commitFiles(repo, ["a.txt", "b.txt"], "base\n");
  const { id, path } = await openOn(repo);
  await beginTurn(id, "session");
  for (const file of ["a.txt", "b.txt"]) writeFileSync(join(path, file), "workspace\n");
  commitFiles(repo, ["a.txt", "b.txt"], "target\n");

  expect((await syncAtStep(id, "session", process.env))?.isConflict).toBe(true);
  writeFileSync(join(path, "a.txt"), "both\n");
  expect(await syncAtStep(id, "session", process.env)).toBeNull();
  expect(await callAction("workspaces.get", { id })).toMatchObject({ conflict: { files: ["b.txt"], toldFiles: ["a.txt", "b.txt"] } });
  writeFileSync(join(path, "b.txt"), "both\n");
  expect(await syncAtStep(id, "session", process.env)).toBeNull();
  expect(await callAction("workspaces.get", { id })).toMatchObject({ state: "open", conflict: null });
});

test("a second move waits while conflict markers are left, then reaches the agent with every file it changed", async () => {
  const repo = await registeredRepo();
  commitFiles(repo, ["a.txt", "b.txt"], "1\n2\n3\n4\n5\n");
  const { id, path } = await openOn(repo);
  await beginTurn(id, "session");
  writeFileSync(join(path, "a.txt"), "workspace\n");
  writeFileSync(join(path, "b.txt"), "1\n2\n3\n4\nworkspace\n");
  commitTo(repo, "a.txt", "target one\n");
  expect((await syncAtStep(id, "session", process.env))?.isConflict).toBe(true);
  const conflicted = readFileSync(join(path, "a.txt"), "utf8");

  commitTo(repo, "b.txt", "target\n2\n3\n4\n5\n");
  const second = commitTo(repo, "a.txt", "target two\n");
  expect(await syncAtStep(id, "session", process.env)).toBeNull();
  expect(readFileSync(join(path, "a.txt"), "utf8")).toBe(conflicted);
  expect(Bun.spawnSync(["git", "merge-base", "--is-ancestor", second, "HEAD"], { cwd: path }).exitCode).toBe(1);

  writeFileSync(join(path, "a.txt"), "workspace and target one\n");
  const told = await syncAtStep(id, "session", process.env);
  expect(told?.isConflict).toBe(true);
  expect(told?.text).toContain("`a.txt`");
  expect(told?.text).toContain("b.txt");
  expect(readFileSync(join(path, "a.txt"), "utf8")).toContain("target two");
  expect(readFileSync(join(path, "b.txt"), "utf8")).toBe("target\n2\n3\n4\nworkspace\n");
});

test("a conflict of commits is told once until its merge is committed, also behind a red tip, and anew for a later one", async () => {
  const repo = await registeredRepo();
  commitFiles(repo, ["a.txt", "b.txt"], "base\n");
  const { id, path } = await openOn(repo);
  await beginTurn(id, "session");
  commitFiles(path, ["a.txt", "b.txt"], "workspace\n");
  commitFiles(repo, ["a.txt", "b.txt"], "target\n");
  expect((await syncAtStep(id, "session", process.env))?.isConflict).toBe(true);

  Bun.spawnSync(["git", "merge", "main"], { cwd: path });
  for (const file of ["a.txt", "b.txt"]) {
    writeFileSync(join(path, file), "both\n");
    expect(await syncAtStep(id, "session", process.env)).toBeNull();
  }
  // The turn ends with the merge not committed: the resting sync keeps the conflict and what was told of it.
  await endTurn(id, "session");
  const greenConfig = readFileSync(join(repo, "factory.yaml"), "utf8");
  commitMergeGate(repo, '["false"]');
  await syncDependents(repo, "main", process.env);
  expect(await callAction("workspaces.get", { id })).toMatchObject({ conflict: { files: ["a.txt", "b.txt"], toldFiles: ["a.txt", "b.txt"] } });

  git(path, "add", "-A");
  git(path, "commit", "--quiet", "-m", "merge main");
  await syncDependents(repo, "main", process.env);
  expect(await callAction("workspaces.get", { id })).toMatchObject({ state: "open", conflict: null });

  writeFileSync(join(repo, "factory.yaml"), greenConfig);
  commitTo(repo, "a.txt", "target again\n");
  await beginTurn(id, "session");
  expect((await syncAtStep(id, "session", process.env))?.text).toContain("`a.txt`");
}, 60_000);

test("a conflict reaches the agent though the affected files could not be found", async () => {
  const repo = await registeredRepo();
  commitFiles(repo, ["a.txt"], "base\n");
  const { id, path } = await openOn(repo);
  await beginTurn(id, "session");
  writeFileSync(join(path, "a.txt"), "workspace\n");
  commitFiles(repo, ["a.txt"], "target\n");
  const affected = spyOn(syncFacts, "affectedFiles").mockRejectedValue(new Error("store_malformed"));
  try {
    expect((await syncAtStep(id, "session", process.env))?.text).toContain("`a.txt`");
    expect(affected).toHaveBeenCalled();
  } finally {
    affected.mockRestore();
  }
});

test("a conflict reaches the agent though the packages could not be refreshed after the sync", async () => {
  const repo = await registeredRepo();
  commitFiles(repo, ["bun.lock"], "base\n");
  const { id, path } = await openOn(repo);
  await beginTurn(id, "session");
  writeFileSync(join(path, "bun.lock"), "workspace\n");
  commitFiles(repo, ["bun.lock"], "target\n");
  const refresh = spyOn(slotFolder, "refreshSlotPackages").mockRejectedValue(new Error("the install failed"));
  try {
    expect((await syncAtStep(id, "session", process.env))?.text).toContain("`bun.lock`");
  } finally {
    refresh.mockRestore();
  }
  const view = await callAction("workspaces.get", { id });
  expect(view).toMatchObject({ conflict: { files: ["bun.lock"], toldFiles: ["bun.lock"] } });
  expect(view).not.toHaveProperty("conflictFiles");
});

test("staged changes hold the step sync back until they are committed", async () => {
  const repo = await registeredRepo();
  const { id, path } = await openOn(repo);
  await beginTurn(id, "session");
  writeFileSync(join(path, "new.txt"), "new\n");
  git(path, "add", "new.txt");
  commitTo(repo, "b.txt", "b\n");

  await syncAtStep(id, "session", process.env);
  expect(git(path, "diff", "--cached", "--name-only")).toBe("new.txt");
  expect(holds(path, "b.txt")).toBe(false);

  git(path, "commit", "--quiet", "-m", "new");
  await syncAtStep(id, "session", process.env);
  expect(holds(path, "b.txt")).toBe(true);
});

test("a red tip reaches nobody; the passing proof of the next one syncs by itself", async () => {
  const repo = await registeredRepo();
  const { path } = await openOn(repo);
  writeFileSync(join(repo, "factory.yaml"), `${readFileSync(join(repo, "factory.yaml"), "utf8")}\nmerge_gates:\n  - [test, -f, green.txt]\n`);
  commitTo(repo, "red.txt", "red\n");
  await callAction("workspaces.targetMoved", { repo, target: "main" });
  const redTip = git(repo, "rev-parse", "main");
  await until(async () => (await proofsOfCommit(repo, redTip))[0]?.state === "failing");
  await runners.ended();
  await syncDependents(repo, "main", process.env);
  expect(holds(path, "red.txt")).toBe(false);

  commitTo(repo, "green.txt", "green\n");
  await callAction("workspaces.targetMoved", { repo, target: "main" });

  await until(() => holds(path, "green.txt"));
}, 60_000);

/** Commits a factory.yaml whose merge gate is `gate` onto the repo's main. */
function commitMergeGate(repo: string, gate: string): void {
  commitTo(repo, "factory.yaml", `${readFileSync(join(repo, "factory.yaml"), "utf8")}\nmerge_gates:\n  - ${gate}\n`);
}

test("a conflict with a tip that is not green is told to nobody, neither while its proof runs nor once it failed", async () => {
  const repo = await registeredRepo();
  const { id, path } = await openOn(repo);
  commitTo(path, "a.txt", "workspace a\n");
  writeFileSync(join(repo, "a.txt"), "target a\n");
  commitMergeGate(repo, '["false"]');
  const tip = git(repo, "rev-parse", "main");

  await beginTurn(id, "session");
  expect(await syncAtStep(id, "session", process.env)).toBeNull();
  await until(async () => (await proofsOfCommit(repo, tip))[0]?.state === "failing");
  expect(await syncAtStep(id, "session", process.env)).toBeNull();
  await endTurn(id, "session");
  await syncDependents(repo, "main", process.env);

  expect(await callAction("workspaces.get", { id })).toMatchObject({ state: "open", conflict: null });
}, 60_000);

test("a host's sync changes nothing under another session's running turn", async () => {
  const repo = await registeredRepo();
  const { id, path } = await openOn(repo);
  await beginTurn(id, "fork");
  commitTo(repo, "b.txt", "b\n");

  expect(await callAction("workspaces.sync", { id })).toMatchObject({ merged: 0, conflict: null });
  expect(holds(path, "b.txt")).toBe(false);

  await endTurn(id, "fork");
  expect(await callAction("workspaces.sync", { id })).toMatchObject({ merged: 1 });
});

test("a session's landing is proven once, and its passing full run brings it to the other workspaces", async () => {
  const repo = await registeredRepo();
  commitMergeGate(repo, '["sleep", "1"]');
  const landing = await openOn(repo);
  const other = await openOn(repo);
  writeFileSync(join(landing.path, "b.txt"), "b\n");

  await callAction("workspaces.land", { id: landing.id });
  await until(() => holds(other.path, "b.txt"), 60_000);

  expect(await proofsOfCommit(repo, git(repo, "rev-parse", "main"))).toHaveLength(1);
}, 90_000);
