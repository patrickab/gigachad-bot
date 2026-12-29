/** Tests of the git reads of repo-map, on temporary repositories. */
import { afterEach, describe, expect, test } from "bun:test";
import { mkdirSync, realpathSync, renameSync, unlinkSync, writeFileSync } from "node:fs";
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
import { cleanUpTestWorld, commitAll, createRepository, createTemporaryDirectory, git, writeRepositoryFile } from "./module-map/test-support.ts";

const UNKNOWN_SHA = "0123456789abcdef0123456789abcdef01234567";

afterEach(cleanUpTestWorld);

describe("trackedFiles, trackedFilesAt, repositoryRoot", () => {
  test("list index and commit paths verbatim and find the top-level", async () => {
    const root = createRepository();
    writeRepositoryFile(root, "a.txt", "a\n");
    writeRepositoryFile(root, "sub dir/b ü.txt", "b\n");
    const firstCommit = commitAll(root, "first");
    writeRepositoryFile(root, "c.txt", "c\n");
    git(root, "add", "c.txt");

    expect(new Set(await trackedFiles(root))).toEqual(new Set(["a.txt", "sub dir/b ü.txt", "c.txt"]));
    expect(new Set(await trackedFilesAt(root, firstCommit))).toEqual(new Set(["a.txt", "sub dir/b ü.txt"]));
    expect(realpathSync(await repositoryRoot(join(root, "sub dir")))).toBe(realpathSync(root));
  });
});

describe("ignoredTrackedFiles", () => {
  test("answers tracked files the ignore file matches and rejects a missing file", async () => {
    const root = createRepository();
    for (const path of ["docs/a.md", "docs/sub/b.md", "a.lock", "keep.lock", "src/x.ts"]) writeRepositoryFile(root, path, "x\n");
    commitAll(root, "files");
    const outsideDirectory = createTemporaryDirectory();
    const ignoreFile = join(outsideDirectory, "ignore");
    writeFileSync(ignoreFile, "docs/\n*.lock\n!keep.lock\n");

    const ignored = await ignoredTrackedFiles(root, [ignoreFile]);

    expect(new Set(ignored)).toEqual(new Set(["docs/a.md", "docs/sub/b.md", "a.lock"]));
    await expect(ignoredTrackedFiles(root, [join(outsideDirectory, "missing")])).rejects.toThrow();
  });
});

describe("headCommit", () => {
  test("reads HEAD", async () => {
    const root = createRepository();
    writeRepositoryFile(root, "a.txt", "a\n");
    commitAll(root, "first");

    const head = await headCommit(root);
    expect(head).toMatch(/^[0-9a-f]{40}$/);
    expect(head).toBe(git(root, "rev-parse", "HEAD"));
  });
});

describe("primaryCheckoutDir, repoStoreName", () => {
  test("answer the primary checkout from itself, a subdirectory and a linked worktree", async () => {
    // The store is named after the checkout's folder
    const root = join(createTemporaryDirectory(), "primary-repo");
    renameSync(createRepository(), root);
    writeRepositoryFile(root, "sub/a.txt", "a\n");
    commitAll(root, "first");
    const worktree = join(createTemporaryDirectory(), "linked-tree");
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
    const files = ["docs/a.md", "docs/sub/b.md", "a.lock", "keep.lock", "changed.txt", "deleted.txt"];
    for (const path of files) writeRepositoryFile(root, path, "x\n");
    writeRepositoryFile(root, "sub/ü.txt", "größe ✓ 日本\n");
    const commitWithoutIgnoreFile = commitAll(root, "files");
    writeRepositoryFile(root, ".repomapignore", "docs/\n*.lock\n!keep.lock\n");
    const commit = commitAll(root, "ignore file");
    writeRepositoryFile(root, "changed.txt", "changed on disk\n");
    writeRepositoryFile(root, "staged.lock", "x\n");
    git(root, "add", "staged.lock");
    unlinkSync(join(root, "deleted.txt"));
    writeRepositoryFile(root, ".repomapignore", "*.txt\n");
    const indexBefore = git(root, "ls-files", "--stage");
    const statusBefore = git(root, "status", "--porcelain");
    const subdirectory = join(root, "sub");
    const defaultIgnoreFile = join(createTemporaryDirectory(), "default-ignore");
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
    writeRepositoryFile(root, "a.txt", "a\n");
    commitAll(root, "first");

    await expect(fileContentsAt(root, UNKNOWN_SHA, ["a.txt"])).rejects.toThrow(Error);
    await expect(ignoredFilesAt(root, UNKNOWN_SHA, ".repomapignore", "/dev/null")).rejects.toThrow(Error);
  });
});

describe("changedPathsByCommit", () => {
  test("answers each commit's paths from the first commit on, without merges", async () => {
    const root = createRepository();
    writeRepositoryFile(root, "a.txt", "a\n");
    writeRepositoryFile(root, "ü b.txt", "b\n");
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
    for (const path of ["a.txt", "b.txt", "c.txt", "old.txt", "same.txt"]) writeRepositoryFile(root, path, `${path}\n`);
    writeRepositoryFile(root, ".gitignore", "*.log\n");
    const base = commitAll(root, "first");
    writeRepositoryFile(root, "a.txt", "changed\n");
    writeRepositoryFile(root, "b.txt", "staged\n");
    git(root, "add", "b.txt");
    unlinkSync(join(root, "c.txt"));
    git(root, "mv", "old.txt", "new.txt");
    writeRepositoryFile(root, "untracked.txt", "u\n");
    writeRepositoryFile(root, "ignored.log", "i\n");

    const changed = await changedPathsSince(root, base);

    expect(changed).toEqual(["a.txt", "b.txt", "c.txt", "new.txt", "old.txt", "untracked.txt"]);
  });

  test("rejects an unknown commit", async () => {
    const root = createRepository();
    writeRepositoryFile(root, "a.txt", "a\n");
    commitAll(root, "first");
    await expect(changedPathsSince(root, UNKNOWN_SHA)).rejects.toThrow(Error);
  });
});
