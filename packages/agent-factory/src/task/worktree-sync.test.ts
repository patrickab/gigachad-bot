/**
 * The sync of a coder's worktree (`worktree-sync.ts`) against throwaway git repos in a temp dir: what the coder has in
 * its working tree after its mainBranch's tip was merged in, and the task's base that follows.
 */
import { afterAll, beforeEach, expect, test } from "bun:test";
import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { type Exec, runCommand } from "../base/run.ts";
import { restoreEnv } from "./core-test-kit.ts";
import { stackCommit } from "./launch.ts";
import { boundarySync, type SyncFacts, syncWorktree } from "./worktree-sync.ts";

const savedEnv = { ...process.env };
process.env.GIT_CONFIG_GLOBAL = "/dev/null";
process.env.GIT_CONFIG_SYSTEM = "/dev/null";
afterAll(() => restoreEnv(savedEnv));

const scratch = realpathSync(mkdtempSync(join(tmpdir(), "factory-worktree-sync-test-")));
afterAll(() => rmSync(scratch, { recursive: true, force: true }));

const TASK = { branch: "task", mainBranch: "main" };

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

test("the merge keeps uncommitted work the synced commit does not touch, and brings in what it changes", async () => {
  writeFileSync(join(worktree, "README.md"), "task readme\n");
  writeFileSync(join(worktree, "new.txt"), "new\n");
  const tip = commitOnMain("other.txt", "main other\n");

  const sync = await syncWorktree(runCommand, worktree, TASK, tip);

  expect(sync?.conflicts).toEqual([]);
  expect(readFileSync(join(worktree, "other.txt"), "utf8")).toBe("main other\n");
  expect(readFileSync(join(worktree, "README.md"), "utf8")).toBe("task readme\n");
  expect(gitIn(worktree, "diff", "--name-only", "HEAD")).toBe("README.md");
  expect(gitIn(worktree, "ls-files", "--others")).toBe("new.txt");
});

test("a file both sides changed holds conflict markers and is listed", async () => {
  writeFileSync(join(worktree, "README.md"), "task readme\n");
  const tip = commitOnMain("README.md", "main readme\n");

  const sync = await syncWorktree(runCommand, worktree, TASK, tip);

  expect(sync?.conflicts).toEqual(["README.md"]);
  const readme = readFileSync(join(worktree, "README.md"), "utf8");
  expect(readme).toContain("<<<<<<<");
  expect(readme).toContain("task readme");
  expect(readme).toContain("main readme");
});

test("the task's base becomes the synced commit", async () => {
  const before = gitIn(repo, "rev-parse", "main");
  const tip = commitOnMain("other.txt", "main other\n");

  const sync = await syncWorktree(runCommand, worktree, TASK, tip);

  expect(sync).toMatchObject({ from: before, to: tip });
  expect(gitIn(worktree, "merge-base", "HEAD", "main")).toBe(tip);
  expect(gitIn(worktree, "symbolic-ref", "--short", "HEAD")).toBe("task");
});

test("a HEAD that conflicts with the synced commit is left as it is: no commit holds markers", async () => {
  writeFileSync(join(worktree, "README.md"), "task readme\n");
  gitIn(worktree, "commit", "--quiet", "-am", "task's round");
  const head = gitIn(worktree, "rev-parse", "HEAD");
  const tip = commitOnMain("README.md", "main readme\n");

  const sync = await syncWorktree(runCommand, worktree, TASK, tip);

  expect(sync).toBeNull();
  expect(gitIn(worktree, "rev-parse", "HEAD")).toBe(head);
  expect(readFileSync(join(worktree, "README.md"), "utf8")).toBe("task readme\n");
});

/** Runs commands for real but fails the first `git <subcommand>`. */
function failingOnce(subcommand: string): Exec {
  let hasFailed = false;
  return async (argv, options) => {
    if (hasFailed || argv[1] !== subcommand) return runCommand(argv, options);
    hasFailed = true;
    return runCommand(["git", "rev-parse", "--verify", "refs/heads/absent"], options);
  };
}

test.each([
  ["before HEAD moved", "update-ref"],
  ["after HEAD moved", "reset"],
])("a sync that fails once the files are placed, %s, leaves files and HEAD as they were", async (_name, failingSubcommand) => {
  writeFileSync(join(worktree, "README.md"), "task readme\n");
  writeFileSync(join(worktree, "new.txt"), "new\n");
  const head = gitIn(worktree, "rev-parse", "HEAD");
  writeFileSync(join(repo, "added.txt"), "added on main\n");
  gitIn(repo, "add", "added.txt");
  const tip = commitOnMain("other.txt", "main other\n");

  await expect(syncWorktree(failingOnce(failingSubcommand), worktree, TASK, tip)).rejects.toThrow(`git ${failingSubcommand}`);

  expect(gitIn(worktree, "rev-parse", "HEAD")).toBe(head);
  expect(gitIn(worktree, "symbolic-ref", "--short", "HEAD")).toBe("task");
  expect(readFileSync(join(worktree, "README.md"), "utf8")).toBe("task readme\n");
  expect(readFileSync(join(worktree, "new.txt"), "utf8")).toBe("new\n");
  expect(readFileSync(join(worktree, "other.txt"), "utf8")).toBe("other\n");
  // Neither the synced commit's files nor a changed index are left behind.
  expect(gitIn(worktree, "status", "--porcelain").split("\n")).toEqual(["M README.md", "?? new.txt"]);
});

test("a task on a stack commit is not synced when its predecessor lands: the landed form of what it edits is no conflict", async () => {
  const facts: SyncFacts = {
    targetGate: async () => ({ state: "green" }),
    changedFiles: async () => [],
    touchedFiles: async () => [],
    affectedFiles: async () => [],
    syncMessage: async ({ conflicts }) => `conflicts: ${conflicts.join(", ")}`,
  };
  const base = gitIn(repo, "rev-parse", "main");
  const landed = commitOnMain("other.txt", "predecessor\n");
  gitIn(repo, "reset", "--quiet", "--hard", base);
  const baseSha = (await stackCommit(runCommand, repo, "main", [{ base, tree: `${landed}^{tree}` }])) ?? "";
  gitIn(worktree, "reset", "--quiet", "--hard", baseSha);
  writeFileSync(join(worktree, "other.txt"), "edited by the task\n");
  gitIn(repo, "reset", "--quiet", "--hard", landed);

  const notice = await boundarySync(runCommand, worktree, { ...TASK, baseSha }, { wave: "w", repo, origin: null }, facts);

  expect(notice).toBeNull();
  expect(readFileSync(join(worktree, "other.txt"), "utf8")).toBe("edited by the task\n");
  expect(gitIn(worktree, "rev-parse", "HEAD")).toBe(baseSha);
});
