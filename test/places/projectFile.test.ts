// Checks `findProjectPlaceFile` and `readCommittedFile` on temp git repositories: the committed default branch decides.
// Every git command gives its identity and ignores global/system config, so the owner's git setup never leaks in.
import { afterAll, describe, expect, test } from "bun:test";
import { mkdir, mkdtemp, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { defaultBranch, findProjectPlaceFile, readCommittedFile } from "../../src/places/projectFile";

const PLACE_FILE = ".agents/place.md";
const GIT_ENVIRONMENT = { ...process.env, GIT_CONFIG_GLOBAL: "/dev/null", GIT_CONFIG_NOSYSTEM: "1" };
const IDENTITY = ["-c", "user.name=Test", "-c", "user.email=test@example.com"];

const temporaryDirectories: string[] = [];

afterAll(async () => {
  await Promise.all(temporaryDirectories.map((directory) => rm(directory, { recursive: true, force: true })));
});

function git(directory: string, ...args: string[]): string {
  const result = Bun.spawnSync(["git", "-C", directory, ...IDENTITY, ...args], { env: GIT_ENVIRONMENT });
  if (result.exitCode !== 0) throw new Error(`git ${args.join(" ")} failed: ${result.stderr.toString()}`);
  return result.stdout.toString().trim();
}

async function temporaryDirectory(): Promise<string> {
  const directory = await realpath(await mkdtemp(join(tmpdir(), "project-file-")));
  temporaryDirectories.push(directory);
  return directory;
}

async function newRepository(branch = "main", directory?: string): Promise<string> {
  const repository = directory ?? (await temporaryDirectory());
  await mkdir(repository, { recursive: true });
  git(repository, "init", "--quiet", "-b", branch);
  return repository;
}

async function writeText(path: string, text: string): Promise<void> {
  await mkdir(dirname(path), { recursive: true });
  await writeFile(path, text);
}

/** Write and commit a file on the checked-out branch; answers the new commit. */
async function commitFile(repository: string, pathInRepo: string, text: string): Promise<string> {
  await writeText(join(repository, pathInRepo), text);
  git(repository, "add", "--", pathInRepo);
  git(repository, "commit", "--quiet", "-m", `write ${pathInRepo}`);
  return git(repository, "rev-parse", "HEAD");
}

async function placeText(cwd: string): Promise<string | undefined> {
  return (await findProjectPlaceFile(cwd))?.text;
}

describe("findProjectPlaceFile", () => {
  test("answers the nearest committed place file upward from a nested cwd", async () => {
    const repository = await newRepository();
    await commitFile(repository, PLACE_FILE, "root");
    const commit = await commitFile(repository, `a/${PLACE_FILE}`, "a");
    const nestedCwd = join(repository, "a", "b", "c");
    await mkdir(nestedCwd, { recursive: true });

    expect(await findProjectPlaceFile(nestedCwd)).toEqual({
      path: join(repository, "a", PLACE_FILE),
      repoRoot: repository,
      commit,
      text: "a",
    });
    expect(await placeText(repository)).toBe("root");
  });

  test("stops at the repo root: a place file above the repo never counts", async () => {
    const outer = await newRepository();
    await commitFile(outer, PLACE_FILE, "outer");
    const inner = await newRepository("main", join(outer, "inner"));
    await commitFile(inner, "README.md", "inner");

    expect(await findProjectPlaceFile(inner)).toBeNull();
  });

  test("ignores an untracked or staged file and answers a committed file's committed text", async () => {
    const repository = await newRepository();
    await commitFile(repository, "README.md", "readme");
    await writeText(join(repository, PLACE_FILE), "untracked");
    expect(await findProjectPlaceFile(repository)).toBeNull();
    git(repository, "add", "--", PLACE_FILE);
    expect(await findProjectPlaceFile(repository)).toBeNull();

    git(repository, "commit", "--quiet", "-m", "place");
    await writeText(join(repository, PLACE_FILE), "edited");
    expect(await placeText(repository)).toBe("untracked");
  });

  test("ignores a file committed only on another branch, also when that branch is checked out", async () => {
    const repository = await newRepository();
    await commitFile(repository, "README.md", "readme");
    git(repository, "checkout", "--quiet", "-b", "feature");
    await commitFile(repository, PLACE_FILE, "feature");

    expect(await findProjectPlaceFile(repository)).toBeNull();
  });

  test("a new commit on the default branch changes commit and text", async () => {
    const repository = await newRepository();
    const firstCommit = await commitFile(repository, PLACE_FILE, "first");
    expect(await findProjectPlaceFile(repository)).toMatchObject({ commit: firstCommit, text: "first" });

    const secondCommit = await commitFile(repository, PLACE_FILE, "second");
    expect(await findProjectPlaceFile(repository)).toMatchObject({ commit: secondCommit, text: "second" });
  });

  test("a linked worktree on another branch answers the default branch's file at the worktree's path", async () => {
    const repository = await newRepository();
    const mainCommit = await commitFile(repository, PLACE_FILE, "main");
    const worktree = join(await temporaryDirectory(), "worktree");
    git(repository, "worktree", "add", "--quiet", "-b", "feature", worktree);
    await commitFile(worktree, PLACE_FILE, "feature");

    expect(await findProjectPlaceFile(worktree)).toEqual({
      path: join(worktree, PLACE_FILE),
      repoRoot: worktree,
      commit: mainCommit,
      text: "main",
    });
  });

  test("the default branch is the one origin/HEAD names, read from the local branch, else from origin", async () => {
    const repository = await newRepository();
    await commitFile(repository, PLACE_FILE, "main");
    git(repository, "checkout", "--quiet", "-b", "trunk");
    const remoteTrunkCommit = await commitFile(repository, PLACE_FILE, "remote trunk");
    git(repository, "update-ref", "refs/remotes/origin/trunk", remoteTrunkCommit);
    git(repository, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/trunk");
    const localTrunkCommit = await commitFile(repository, PLACE_FILE, "local trunk");

    expect(await findProjectPlaceFile(repository)).toMatchObject({ commit: localTrunkCommit, text: "local trunk" });

    git(repository, "checkout", "--quiet", "main");
    git(repository, "branch", "--quiet", "-D", "trunk");
    expect(await findProjectPlaceFile(repository)).toMatchObject({ commit: remoteTrunkCommit, text: "remote trunk" });
  });

  test("without origin/HEAD the default branch is main, else master", async () => {
    const repository = await newRepository("master");
    await commitFile(repository, PLACE_FILE, "master");
    expect(await placeText(repository)).toBe("master");

    git(repository, "checkout", "--quiet", "-b", "main");
    await commitFile(repository, PLACE_FILE, "main");
    git(repository, "checkout", "--quiet", "master");
    expect(await placeText(repository)).toBe("main");
  });

  test("a repository without a default branch answers null", async () => {
    const withOtherBranchOnly = await newRepository("develop");
    await commitFile(withOtherBranchOnly, PLACE_FILE, "develop");
    const withoutCommits = await newRepository();
    await writeText(join(withoutCommits, PLACE_FILE), "uncommitted");

    expect(await findProjectPlaceFile(withOtherBranchOnly)).toBeNull();
    expect(await findProjectPlaceFile(withoutCommits)).toBeNull();
  });

  test("a cwd outside any repository, missing, or in a bare repository answers null", async () => {
    const outside = await temporaryDirectory();
    await writeText(join(outside, PLACE_FILE), "not in a repo");
    const bare = await temporaryDirectory();
    git(bare, "init", "--quiet", "--bare", "-b", "main");

    expect(await findProjectPlaceFile(outside)).toBeNull();
    expect(await findProjectPlaceFile(join(outside, "missing"))).toBeNull();
    expect(await findProjectPlaceFile(bare)).toBeNull();
  });
});

describe("readCommittedFile", () => {
  test("answers a file's text at a commit and null for a path absent at that commit", async () => {
    const repository = await newRepository();
    const firstCommit = await commitFile(repository, "roles/coder.md", "committed");
    await writeText(join(repository, "roles", "coder.md"), "edited");
    await commitFile(repository, "roles/later.md", "later");

    expect(await readCommittedFile(repository, firstCommit, join(repository, "roles", "coder.md"))).toBe("committed");
    expect(await readCommittedFile(repository, firstCommit, join(repository, "roles", "later.md"))).toBeNull();
    expect(await readCommittedFile(repository, firstCommit, join(repository, "roles", "missing.md"))).toBeNull();
  });
});

test("the package root exports the default-branch rule so consumers never copy it", async () => {
  const root = await import("../../src/index");
  expect(typeof root.defaultBranch).toBe("function");
  expect(typeof root.defaultBranchCommit).toBe("function");
  expect(typeof root.findProjectPlaceFile).toBe("function");
  expect(typeof root.readCommittedFile).toBe("function");
});

test("defaultBranch answers the branch name with its commit, master when there is no main", async () => {
  const repository = await newRepository("master");
  const commit = await commitFile(repository, "README.md", "x");
  expect(await defaultBranch(repository)).toEqual({ branch: "master", commit });
});
