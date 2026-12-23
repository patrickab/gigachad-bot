/** `removeWorktree` on a real temporary repository: folder and git's note of the worktree are gone afterwards. */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { commitTitlesIfPresent, diffFileCountsIfPresent, removeWorktree } from "./git.ts";
import { runCommand } from "./run.ts";

let root: string;
let repo: string;

function git(cwd: string, ...args: string[]): string {
  const result = spawnSync("git", args, { cwd, encoding: "utf8" });
  if (result.status !== 0) throw new Error(`git ${args.join(" ")}: ${result.stderr}`);
  return result.stdout.trim();
}

const listedWorktrees = (): string[] =>
  git(repo, "worktree", "list", "--porcelain")
    .split("\n")
    .filter((line) => line.startsWith("worktree "))
    .map((line) => line.slice("worktree ".length));

function addWorktree(name: string): string {
  const path = join(root, name);
  git(repo, "worktree", "add", "--quiet", "--detach", path);
  return path;
}

beforeEach(() => {
  root = realpathSync(mkdtempSync(join(tmpdir(), "git-remove-worktree-")));
  repo = join(root, "repo");
  git(root, "init", "--quiet", "-b", "main", repo);
  writeFileSync(join(repo, "file.txt"), "v1");
  git(repo, "add", "-A");
  git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "--quiet", "-m", "v1");
});

afterEach(() => {
  rmSync(root, { recursive: true, force: true });
});

test("removeWorktree removes a worktree with changed and untracked files, folder and git's note", async () => {
  const path = addWorktree("dirty");
  writeFileSync(join(path, "file.txt"), "changed");
  writeFileSync(join(path, "untracked.txt"), "new");

  await removeWorktree(runCommand, repo, path);

  expect(existsSync(path)).toBe(false);
  expect(listedWorktrees()).toEqual([repo]);
});

test.each([
  ["", false],
  [" locked", true],
])("removeWorktree drops git's note of a%s worktree whose folder is already gone", async (_case, isLocked) => {
  const path = addWorktree("gone");
  if (isLocked) git(repo, "worktree", "lock", path);
  rmSync(path, { recursive: true, force: true });

  await removeWorktree(runCommand, repo, path);

  expect(listedWorktrees()).toEqual([repo]);
});

test("removeWorktree refuses the repository's main working tree and leaves it in place", async () => {
  await expect(removeWorktree(runCommand, repo, repo)).rejects.toThrow("main working tree");

  expect(existsSync(join(repo, ".git"))).toBe(true);
  expect(existsSync(join(repo, "file.txt"))).toBe(true);
});

test("removeWorktree of a path that never was a worktree is no error", async () => {
  await removeWorktree(runCommand, repo, join(root, "never"));

  expect(listedWorktrees()).toEqual([repo]);
});

test("the reads of records answer nothing for a repository that no longer exists", async () => {
  const commit = git(repo, "rev-parse", "HEAD");
  rmSync(repo, { recursive: true });

  expect(await commitTitlesIfPresent(runCommand, repo, [commit])).toEqual(new Map());
  expect(await diffFileCountsIfPresent(runCommand, repo, commit, commit)).toBeNull();
});
