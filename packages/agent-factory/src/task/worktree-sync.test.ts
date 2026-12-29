/**
 * When a coder's worktree is synced (`worktree-sync.ts`), against throwaway git repos in a temp dir. The merge itself is
 * tested in `central-worktree/sync.test.ts`.
 */
import { beforeEach, expect, test } from "bun:test";
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { runCommand } from "../base/run.ts";
import { git } from "../base/base-test-kit.ts";
import { stackCommit } from "./launch.ts";
import type { SyncRecords } from "../central-worktree/central.ts";
import { CHECKOUT_TASK, commitOnMain, makeTaskCheckout } from "../central-worktree/central-test-kit.ts";
import { useCoreFixture } from "./core-test-kit.ts";
import { boundarySync } from "./worktree-sync.ts";

useCoreFixture();

/** Records by which every commit of the target is green and no task resolves a conflict. */
const RECORDS: SyncRecords = {
  landed: { isWaveMerge: async () => false, isPlanLanding: async () => true },
  servedSpecifications: async () => [],
  isWaveConflictTask: async () => false,
};

let repo: string;
let worktree: string;
beforeEach(() => ({ repo, worktree } = makeTaskCheckout()));

test("a tip that conflicts with the coder's commits is told once, a new one again, and the worktree stays as it is", async () => {
  const baseSha = git(repo, "rev-parse", "main");
  writeFileSync(join(worktree, "README.md"), "task readme\n");
  git(worktree, "commit", "--quiet", "-am", "task's round");
  writeFileSync(join(worktree, "other.txt"), "uncommitted\n");
  const head = git(worktree, "rev-parse", "HEAD");
  const sync = () => boundarySync(runCommand, worktree, { ...CHECKOUT_TASK, baseSha }, undefined, RECORDS);
  const tip = commitOnMain(repo, "README.md", "main readme\n");

  const first = await sync();
  const repeated = await sync();

  expect(first).toContain(tip);
  expect(first).toContain("README.md");
  expect(repeated).toBeNull();
  expect(git(worktree, "rev-parse", "HEAD")).toBe(head);
  expect(readFileSync(join(worktree, "README.md"), "utf8")).toBe("task readme\n");
  expect(git(worktree, "status", "--porcelain")).toBe("M other.txt");

  const newTip = commitOnMain(repo, "README.md", "main readme again\n");

  expect(await sync()).toContain(newTip);
});

test("neither a wave's conflict task nor a merge's conflict round is told of a conflict", async () => {
  writeFileSync(join(worktree, "README.md"), "task readme\n");
  git(worktree, "commit", "--quiet", "-am", "task's round");
  commitOnMain(repo, "README.md", "main readme\n");
  const record = { id: "t", wave: "w", repo, origin: null };
  const conflictTaskRecords: SyncRecords = { ...RECORDS, isWaveConflictTask: async () => true };
  const task = { ...CHECKOUT_TASK, baseSha: "" };

  const ofConflictTask = await boundarySync(runCommand, worktree, task, record, conflictTaskRecords);
  const inConflictRound = await boundarySync(runCommand, worktree, task, record, RECORDS, true);

  expect([ofConflictTask, inConflictRound]).toEqual([null, null]);
});

test("a task on a stack commit is not synced when its predecessor lands: the landed form of what it edits is no conflict", async () => {
  const base = git(repo, "rev-parse", "main");
  const landed = commitOnMain(repo, "other.txt", "predecessor\n");
  git(repo, "reset", "--quiet", "--hard", base);
  const baseSha = (await stackCommit(runCommand, repo, "main", [{ base, tree: `${landed}^{tree}` }])) ?? "";
  git(worktree, "reset", "--quiet", "--hard", baseSha);
  writeFileSync(join(worktree, "other.txt"), "edited by the task\n");
  git(repo, "reset", "--quiet", "--hard", landed);

  const notice = await boundarySync(runCommand, worktree, { ...CHECKOUT_TASK, baseSha }, { id: "t", wave: "w", repo, origin: null }, RECORDS);

  expect(notice).toBeNull();
  expect(readFileSync(join(worktree, "other.txt"), "utf8")).toBe("edited by the task\n");
  expect(git(worktree, "rev-parse", "HEAD")).toBe(baseSha);
});
