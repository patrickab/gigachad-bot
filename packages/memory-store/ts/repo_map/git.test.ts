import { afterEach, describe, expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, realpathSync, rmSync, unlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  changedPathsByCommit,
  changedPathsSince,
  fileContentsAt,
  headCommit,
  ignoredFilesAt,
  ignoredTrackedFiles,
  primaryCheckoutDir,
  repoStoreName,
  repositoryRoot,
  trackedFiles,
  trackedFilesAt,
} from "./git.ts";

const UNKNOWN_SHA = "0123456789abcdef0123456789abcdef01234567";
const temporaryDirs: string[] = [];

afterEach(() => {
  for (const directory of temporaryDirs.splice(0)) rmSync(directory, { recursive: true, force: true });
});

function git(directory: string, ...args: string[]): string {
  const result = Bun.spawnSync(["git", ...args], { cwd: directory });
  if (result.exitCode !== 0) throw new Error(`git ${args.join(" ")}: ${result.stderr.toString()}`);
  return result.stdout.toString().trim();
}

/** Create an initialized repository in a fresh temporary directory, under `name` when given. */
function createRepository(name = "repo"): string {
  const parent = mkdtempSync(join(tmpdir(), "repo-map-git-"));
  temporaryDirs.push(parent);
  const root = join(parent, name);
  mkdirSync(root);
  git(root, "init", "-q");
  git(root, "config", "user.name", "Test");
  git(root, "config", "user.email", "test@example.com");
  return root;
}

function writeFile(root: string, path: string, content: string | Uint8Array): void {
  writeFileSync(join(root, path), content);
}

function commitAll(root: string, message: string): string {
  git(root, "add", "-A");
  git(root, "commit", "-q", "-m", message);
  return git(root, "rev-parse", "HEAD");
}

describe("trackedFiles, trackedFilesAt, repositoryRoot", () => {
  test("list index and commit paths verbatim and find the top-level", async () => {
    const root = createRepository();
    mkdirSync(join(root, "sub dir"));
    writeFile(root, "a.txt", "a\n");
    writeFile(root, "sub dir/b ü.txt", "b\n");
    const firstCommit = commitAll(root, "first");
    writeFile(root, "c.txt", "c\n");
    git(root, "add", "c.txt");

    expect(new Set(await trackedFiles(root))).toEqual(new Set(["a.txt", "sub dir/b ü.txt", "c.txt"]));
    expect(new Set(await trackedFilesAt(root, firstCommit))).toEqual(new Set(["a.txt", "sub dir/b ü.txt"]));
    expect(realpathSync(await repositoryRoot(join(root, "sub dir")))).toBe(realpathSync(root));
  });
});

describe("trackedFiles, trackedFilesAt and a left-over .repo-map/", () => {
  test("leave out committed paths inside .repo-map/ of the top-level and keep paths that only resemble it", async () => {
    const root = createRepository();
    for (const directory of [".repo-map/notes", ".repo-map-x", "sub/.repo-map"]) mkdirSync(join(root, directory), { recursive: true });
    writeFile(root, "a.txt", "a\n");
    writeFile(root, ".repo-map/.gitignore", "*\n");
    writeFile(root, ".repo-map/notes/a.txt.jsonl", "{}\n");
    writeFile(root, ".repo-map-x/y.txt", "y\n");
    writeFile(root, "sub/.repo-map/x", "x\n");
    const commit = commitAll(root, "with store");
    const sourceFiles = new Set(["a.txt", ".repo-map-x/y.txt", "sub/.repo-map/x"]);

    expect(new Set(await trackedFiles(root))).toEqual(sourceFiles);
    expect(new Set(await trackedFilesAt(root, commit))).toEqual(sourceFiles);
  });
});

describe("ignoredTrackedFiles", () => {
  test("answers tracked files the ignore file matches and rejects a missing file", async () => {
    const root = createRepository();
    mkdirSync(join(root, "docs/sub"), { recursive: true });
    mkdirSync(join(root, "src"));
    for (const path of ["docs/a.md", "docs/sub/b.md", "a.lock", "keep.lock", "src/x.ts"]) writeFile(root, path, "x\n");
    commitAll(root, "files");
    const ignoreFile = join(root, "..", "ignore");
    writeFileSync(ignoreFile, "docs/\n*.lock\n!keep.lock\n");

    const ignored = await ignoredTrackedFiles(root, [ignoreFile]);

    expect(new Set(ignored)).toEqual(new Set(["docs/a.md", "docs/sub/b.md", "a.lock"]));
    await expect(ignoredTrackedFiles(root, [join(root, "..", "missing")])).rejects.toThrow();
  });
});

describe("headCommit", () => {
  test("reads HEAD", async () => {
    const root = createRepository();
    writeFile(root, "a.txt", "a\n");
    commitAll(root, "first");

    const head = await headCommit(root);
    expect(head).toMatch(/^[0-9a-f]{40}$/);
    expect(head).toBe(git(root, "rev-parse", "HEAD"));
  });
});

describe("primaryCheckoutDir, repoStoreName", () => {
  test("answer the primary checkout from itself, a subdirectory and a linked worktree", async () => {
    const root = createRepository("primary-repo");
    mkdirSync(join(root, "sub"));
    writeFile(root, "sub/a.txt", "a\n");
    commitAll(root, "first");
    const worktreeParent = mkdtempSync(join(tmpdir(), "repo-map-worktree-"));
    temporaryDirs.push(worktreeParent);
    const worktree = join(worktreeParent, "linked-tree");
    git(root, "worktree", "add", "-q", worktree);

    for (const directory of [root, join(root, "sub"), worktree]) {
      expect(realpathSync(await primaryCheckoutDir(directory))).toBe(realpathSync(root));
      expect(await repoStoreName(directory)).toBe("primary-repo");
    }
  });
});

describe("ignoredFilesAt, fileContentsAt", () => {
  test("answer from the commit's tree, whatever the index and the working tree hold, and write neither", async () => {
    const root = createRepository();
    mkdirSync(join(root, "docs/sub"), { recursive: true });
    mkdirSync(join(root, "sub"));
    const files = ["docs/a.md", "docs/sub/b.md", "a.lock", "keep.lock", "changed.txt", "deleted.txt"];
    for (const path of files) writeFile(root, path, "x\n");
    writeFile(root, "sub/ü.txt", "größe ✓ 日本\n");
    const commitWithoutIgnoreFile = commitAll(root, "files");
    writeFile(root, ".repomapignore", "docs/\n*.lock\n!keep.lock\n");
    const commit = commitAll(root, "ignore file");
    writeFile(root, "changed.txt", "changed on disk\n");
    writeFile(root, "staged.lock", "x\n");
    git(root, "add", "staged.lock");
    unlinkSync(join(root, "deleted.txt"));
    writeFile(root, ".repomapignore", "*.txt\n");
    const indexBefore = git(root, "ls-files", "--stage");
    const statusBefore = git(root, "status", "--porcelain");
    const subdirectory = join(root, "sub");
    const defaultIgnoreFile = join(root, "..", "default-ignore");
    writeFileSync(defaultIgnoreFile, "keep.lock\nchanged.txt\n");

    const ignored = await ignoredFilesAt(subdirectory, commit, ".repomapignore", defaultIgnoreFile);
    const ignoredWithoutIgnoreFile = await ignoredFilesAt(root, commitWithoutIgnoreFile, ".repomapignore", defaultIgnoreFile);
    const requested = ["sub/ü.txt", "changed.txt", "deleted.txt", "staged.lock", "missing.txt", "sub"];
    const contents = await fileContentsAt(subdirectory, commit, requested);

    expect(new Set(ignored)).toEqual(new Set(["docs/a.md", "docs/sub/b.md", "a.lock", "changed.txt"]));
    expect(new Set(ignoredWithoutIgnoreFile)).toEqual(new Set(["keep.lock", "changed.txt"]));
    expect(contents).toEqual(
      new Map([
        ["sub/ü.txt", "größe ✓ 日本\n"],
        ["changed.txt", "x\n"],
        ["deleted.txt", "x\n"],
      ]),
    );
    expect(git(root, "ls-files", "--stage")).toBe(indexBefore);
    expect(git(root, "status", "--porcelain")).toBe(statusBefore);
  });

  test("reject an unknown commit", async () => {
    const root = createRepository();
    writeFile(root, "a.txt", "a\n");
    commitAll(root, "first");

    await expect(fileContentsAt(root, UNKNOWN_SHA, ["a.txt"])).rejects.toThrow(Error);
    await expect(ignoredFilesAt(root, UNKNOWN_SHA, ".repomapignore", "/dev/null")).rejects.toThrow(Error);
  });
});

describe("changedPathsByCommit", () => {
  test("answers each commit's paths from the first commit on, without merges", async () => {
    const root = createRepository();
    writeFile(root, "a.txt", "a\n");
    writeFile(root, "ü b.txt", "b\n");
    commitAll(root, "first");
    git(root, "checkout", "-q", "-b", "side");
    git(root, "mv", "a.txt", "moved.txt");
    commitAll(root, "move");
    git(root, "checkout", "-q", "-");
    git(root, "merge", "-q", "--no-ff", "-m", "merge", "side");
    git(root, "commit", "-q", "--allow-empty", "-m", "empty");
    unlinkSync(join(root, "ü b.txt"));
    commitAll(root, "delete");

    const commits = await changedPathsByCommit(root);

    expect(commits.sort()).toEqual([[], ["a.txt", "moved.txt"], ["a.txt", "ü b.txt"], ["ü b.txt"]]);
  });
});

describe("changedPathsSince", () => {
  test("answers changed, staged, deleted, renamed and untracked paths but no ignored one", async () => {
    const root = createRepository();
    for (const path of ["a.txt", "b.txt", "c.txt", "old.txt", "same.txt"]) writeFile(root, path, `${path}\n`);
    writeFile(root, ".gitignore", "*.log\n");
    const base = commitAll(root, "first");
    writeFile(root, "a.txt", "changed\n");
    writeFile(root, "b.txt", "staged\n");
    git(root, "add", "b.txt");
    unlinkSync(join(root, "c.txt"));
    git(root, "mv", "old.txt", "new.txt");
    writeFile(root, "untracked.txt", "u\n");
    writeFile(root, "ignored.log", "i\n");

    const changed = await changedPathsSince(root, base);

    expect(changed).toEqual(["a.txt", "b.txt", "c.txt", "new.txt", "old.txt", "untracked.txt"]);
  });

  test("rejects an unknown commit", async () => {
    const root = createRepository();
    writeFile(root, "a.txt", "a\n");
    commitAll(root, "first");
    await expect(changedPathsSince(root, UNKNOWN_SHA)).rejects.toThrow(Error);
  });
});
