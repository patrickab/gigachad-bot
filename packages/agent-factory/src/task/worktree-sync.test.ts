/**
 * When a coder's worktree is synced (`worktree-sync.ts`), against throwaway git repos in a temp dir. The merge itself is
 * tested in `central-worktree/sync.test.ts`.
 */
import { afterAll, beforeEach, expect, test } from "bun:test";
import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { runCommand } from "../base/run.ts";
import { restoreEnv } from "../base/base-test-kit.ts";
import { stackCommit } from "./launch.ts";
import type { SyncRecords } from "../central-worktree/central.ts";
import { boundarySync } from "./worktree-sync.ts";

const savedEnv = { ...process.env };
process.env.GIT_CONFIG_GLOBAL = "/dev/null";
process.env.GIT_CONFIG_SYSTEM = "/dev/null";
afterAll(() => restoreEnv(savedEnv));

const scratch = realpathSync(mkdtempSync(join(tmpdir(), "factory-worktree-sync-test-")));
afterAll(() => rmSync(scratch, { recursive: true, force: true }));

const TASK = { branch: "task", mainBranch: "main" };
/** Records by which every commit of the target is green and no task resolves a conflict. */
const RECORDS: SyncRecords = {
  landed: { isWaveMerge: async () => false, isPlanLanding: async () => true },
  servedSpecifications: async () => [],
  isWaveConflictTask: async () => false,
};

function gitIn(root: string, ...args: string[]): string {
  return execFileSync("git", ["-C", root, ...args], { encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] }).trim();
}

let repo: string;
let worktree: string;
let counter = 0;

/** A repo on `main` holding `README.md` and `other.txt`, and a task worktree on `task` off it. */
beforeEach(() => {
  counter += 1;
  repo = join(scratch, `repo-${counter}`);
  worktree = join(scratch, `wt-${counter}`);
  mkdirSync(repo);
  gitIn(repo, "init", "--quiet", "--initial-branch", "main");
  gitIn(repo, "config", "user.name", "Factory Test");
  gitIn(repo, "config", "user.email", "factory@test.invalid");
  writeFileSync(join(repo, "README.md"), "readme\n");
  writeFileSync(join(repo, "other.txt"), "other\n");
  gitIn(repo, "add", "-A");
  gitIn(repo, "commit", "--quiet", "-m", "base");
  gitIn(repo, "worktree", "add", "--quiet", "-b", "task", worktree, "main");
});

/** Commits `content` to `file` on main; the new tip. */
function commitOnMain(file: string, content: string): string {
  writeFileSync(join(repo, file), content);
  gitIn(repo, "commit", "--quiet", "-am", `main edit of ${file}`);
  return gitIn(repo, "rev-parse", "main");
}

test("a tip that conflicts with the coder's commits is told once, a new one again, and the worktree stays as it is", async () => {
  const baseSha = gitIn(repo, "rev-parse", "main");
  writeFileSync(join(worktree, "README.md"), "task readme\n");
  gitIn(worktree, "commit", "--quiet", "-am", "task's round");
  writeFileSync(join(worktree, "other.txt"), "uncommitted\n");
  const head = gitIn(worktree, "rev-parse", "HEAD");
  const sync = () => boundarySync(runCommand, worktree, { ...TASK, baseSha }, undefined, RECORDS);
  const tip = commitOnMain("README.md", "main readme\n");

  const first = await sync();
  const repeated = await sync();

  expect(first).toContain(tip);
  expect(first).toContain("README.md");
  expect(repeated).toBeNull();
  expect(gitIn(worktree, "rev-parse", "HEAD")).toBe(head);
  expect(readFileSync(join(worktree, "README.md"), "utf8")).toBe("task readme\n");
  expect(gitIn(worktree, "status", "--porcelain")).toBe("M other.txt");

  const newTip = commitOnMain("README.md", "main readme again\n");

  expect(await sync()).toContain(newTip);
});

test("neither a wave's conflict task nor a merge's conflict round is told of a conflict", async () => {
  writeFileSync(join(worktree, "README.md"), "task readme\n");
  gitIn(worktree, "commit", "--quiet", "-am", "task's round");
  commitOnMain("README.md", "main readme\n");
  const record = { id: "t", wave: "w", repo, origin: null };
  const conflictTaskRecords: SyncRecords = { ...RECORDS, isWaveConflictTask: async () => true };
  const task = { ...TASK, baseSha: "" };

  const ofConflictTask = await boundarySync(runCommand, worktree, task, record, conflictTaskRecords);
  const inConflictRound = await boundarySync(runCommand, worktree, task, record, RECORDS, true);

  expect([ofConflictTask, inConflictRound]).toEqual([null, null]);
});

test("a task on a stack commit is not synced when its predecessor lands: the landed form of what it edits is no conflict", async () => {
  const base = gitIn(repo, "rev-parse", "main");
  const landed = commitOnMain("other.txt", "predecessor\n");
  gitIn(repo, "reset", "--quiet", "--hard", base);
  const baseSha = (await stackCommit(runCommand, repo, "main", [{ base, tree: `${landed}^{tree}` }])) ?? "";
  gitIn(worktree, "reset", "--quiet", "--hard", baseSha);
  writeFileSync(join(worktree, "other.txt"), "edited by the task\n");
  gitIn(repo, "reset", "--quiet", "--hard", landed);

  const notice = await boundarySync(runCommand, worktree, { ...TASK, baseSha }, { id: "t", wave: "w", repo, origin: null }, RECORDS);

  expect(notice).toBeNull();
  expect(readFileSync(join(worktree, "other.txt"), "utf8")).toBe("edited by the task\n");
  expect(gitIn(worktree, "rev-parse", "HEAD")).toBe(baseSha);
});
