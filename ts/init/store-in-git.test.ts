/**
 * The git behaviour of an initialised repository, through the public operations and real git commands.
 *
 * - Holds what follows from the store layout, the resolver and the tracked-file filter together: merges of different
 *   subjects are clean, the same subject conflicts in its own log until one side is taken whole, a linked worktree
 *   uses its own checkout's store, committed store files are never source
 * - Writes pass a store name an initialised checkout ignores; a write that used it would hit memory-store's test-run
 *   refusal of its real root
 * - Works with ts/init/init.ts, ts/notes, ts/pages, ts/module-map and the helpers of ts/module-map/test-support.ts
 */
import { afterEach, describe, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { join } from "node:path";
import { IN_REPOSITORY_STORE_DIRECTORY } from "../git.ts";
import { readModuleMap } from "../module-map/index.ts";
import { cleanUpTestWorld, commitAll, createRepository, createTemporaryDirectory, git, writeRepositoryFile } from "../module-map/test-support.ts";
import { readNote } from "../notes/read.ts";
import { readRepository } from "../notes/snapshot.ts";
import { writeNote } from "../notes/write.ts";
import { readPage, writeOverview } from "../pages/page.ts";
import { resolveStore } from "../store.ts";
import { RepoMapError, type Author, type DirectoryPath } from "../types.ts";
import { init } from "./init.ts";

afterEach(cleanUpTestWorld);

const coder: Author = { role: "coder", id: "c-1" };
const ignoredStore = { store: "ignored-by-an-initialised-checkout" };
const NOTE_LOG = ".repo-map/notes/ts/a.ts.jsonl";
const OVERVIEW_LOG = ".repo-map/overviews/ts.jsonl";

interface Repository {
  directory: string;
  mainBranch: string;
}

/** A repository with sources in `ts/` and `lib/`, initialised and committed with an empty store. */
async function createInitialisedRepository(): Promise<Repository> {
  const directory = createRepository();
  writeRepositoryFile(directory, "ts/a.ts", "/** Alpha module. */\nexport const a = 1;\n");
  writeRepositoryFile(directory, "ts/b.ts", "/** Beta module. */\nexport const b = 2;\n");
  writeRepositoryFile(directory, "lib/c.ts", "/** Gamma module. */\nexport const c = 3;\n");
  commitAll(directory, "sources");
  await init(directory, { root: createTemporaryDirectory() });
  commitAll(directory, "repo-map init");
  return { directory, mainBranch: git(directory, "rev-parse", "--abbrev-ref", "HEAD") };
}

async function writeTestNote(checkout: string, path: string, summary: string): Promise<void> {
  const { contentHash } = await readNote(checkout, path);
  await writeNote({ repositoryDir: checkout, ...ignoredStore, path, contentHash: contentHash!, author: coder, summary, description: "", consumes: [], provides: [] });
}

async function writeTestOverview(checkout: string, directory: DirectoryPath, text: string): Promise<void> {
  const { overview } = await readPage(checkout, directory, ignoredStore);
  await writeOverview({ repositoryDir: checkout, ...ignoredStore, directory, base: overview?.version ?? null, author: coder, text });
}

const noteSummary = async (checkout: string, path: string): Promise<string | undefined> => (await readNote(checkout, path)).note?.summary;

const overviewText = async (checkout: string, directory: DirectoryPath): Promise<string | undefined> => (await readPage(checkout, directory, ignoredStore)).overview?.text;

/** Create `branch` at the main branch, run `write` on it and commit. */
async function commitOnBranch(repository: Repository, branch: string, write: () => Promise<void>): Promise<void> {
  git(repository.directory, "checkout", "-q", "-b", branch, repository.mainBranch);
  await write();
  commitAll(repository.directory, `writes of ${branch}`);
}

/** Merge `branch` into the checked-out branch; answer git's exit code, a conflict being no failure here. */
function merge(checkout: string, branch: string): number {
  return Bun.spawnSync(["git", "merge", "-q", "--no-edit", branch], { cwd: checkout }).exitCode;
}

async function readFailure(read: Promise<unknown>): Promise<RepoMapError> {
  try {
    await read;
  } catch (error) {
    if (error instanceof RepoMapError) return error;
    throw error;
  }
  throw new Error("expected the read to fail with a RepoMapError, it answered");
}

const isStorePath = (path: string): boolean => path === IN_REPOSITORY_STORE_DIRECTORY || path.startsWith(`${IN_REPOSITORY_STORE_DIRECTORY}/`);

describe("merging branches of an initialised repository", () => {
  test("different subjects merge cleanly and both sides read afterwards", async () => {
    const repository = await createInitialisedRepository();
    await commitOnBranch(repository, "left", async () => {
      await writeTestNote(repository.directory, "ts/a.ts", "Alpha from left.");
      await writeTestOverview(repository.directory, "ts", "Sources from left.");
    });
    await commitOnBranch(repository, "right", async () => {
      await writeTestNote(repository.directory, "lib/c.ts", "Gamma from right.");
      await writeTestOverview(repository.directory, "lib", "Library from right.");
    });

    git(repository.directory, "checkout", "-q", "left");
    expect(merge(repository.directory, "right")).toBe(0);

    expect(await noteSummary(repository.directory, "ts/a.ts")).toBe("Alpha from left.");
    expect(await noteSummary(repository.directory, "lib/c.ts")).toBe("Gamma from right.");
    expect(await overviewText(repository.directory, "ts")).toBe("Sources from left.");
    expect(await overviewText(repository.directory, "lib")).toBe("Library from right.");
  });

  test("the same subject conflicts in its log, the read refuses it until one side is taken whole", async () => {
    const repository = await createInitialisedRepository();
    await commitOnBranch(repository, "left", async () => {
      await writeTestNote(repository.directory, "ts/a.ts", "Alpha from left.");
      await writeTestOverview(repository.directory, "ts", "Sources from left.");
    });
    await commitOnBranch(repository, "right", async () => {
      await writeTestNote(repository.directory, "ts/a.ts", "Alpha from right.");
      await writeTestOverview(repository.directory, "ts", "Sources from right.");
      await writeTestOverview(repository.directory, "lib", "Library from right.");
    });

    git(repository.directory, "checkout", "-q", "left");
    expect(merge(repository.directory, "right")).not.toBe(0);
    expect(git(repository.directory, "diff", "--name-only", "--diff-filter=U").split("\n")).toEqual([NOTE_LOG, OVERVIEW_LOG]);

    const noteFailure = await readFailure(readNote(repository.directory, "ts/a.ts"));
    expect(noteFailure.code).toBe("store_conflict");
    expect(noteFailure.message).toContain(join(repository.directory, NOTE_LOG));
    const overviewFailure = await readFailure(readPage(repository.directory, "ts", ignoredStore));
    expect(overviewFailure.code).toBe("store_conflict");
    expect(overviewFailure.message).toContain(join(repository.directory, OVERVIEW_LOG));
    expect(await overviewText(repository.directory, "lib")).toBe("Library from right.");

    git(repository.directory, "checkout", "--theirs", "--", NOTE_LOG);
    git(repository.directory, "add", NOTE_LOG);
    git(repository.directory, "checkout", "--ours", "--", OVERVIEW_LOG);
    git(repository.directory, "add", OVERVIEW_LOG);

    expect(await noteSummary(repository.directory, "ts/a.ts")).toBe("Alpha from right.");
    expect(await overviewText(repository.directory, "ts")).toBe("Sources from left.");
  });
});

describe("a linked worktree of an initialised repository", () => {
  test("reads the store committed at its commit and writes to its own store only", async () => {
    const repository = await createInitialisedRepository();
    await writeTestNote(repository.directory, "ts/a.ts", "Alpha committed.");
    commitAll(repository.directory, "note of ts/a.ts");
    const worktree = join(createTemporaryDirectory(), "worktree");
    git(repository.directory, "worktree", "add", "-q", "-b", "linked", worktree);
    await writeTestNote(repository.directory, "ts/a.ts", "Alpha uncommitted in the primary checkout.");

    await writeTestNote(worktree, "ts/b.ts", "Beta from the worktree.");

    expect((await resolveStore(worktree)).directory).toBe(join(worktree, IN_REPOSITORY_STORE_DIRECTORY));
    expect(await noteSummary(worktree, "ts/a.ts")).toBe("Alpha committed.");
    expect(await noteSummary(worktree, "ts/b.ts")).toBe("Beta from the worktree.");
    expect(git(worktree, "status", "--porcelain", "--untracked-files=all")).toBe("?? .repo-map/notes/ts/b.ts.jsonl");
    expect(await noteSummary(repository.directory, "ts/b.ts")).toBeUndefined();
    expect(existsSync(join(repository.directory, ".repo-map/notes/ts/b.ts.jsonl"))).toBe(false);
  });
});

describe("a committed store", () => {
  test("is never source: not in the module map or the snapshot, no stale reason, no note state changes", async () => {
    const repository = await createInitialisedRepository();
    await writeTestNote(repository.directory, "ts/a.ts", "Alpha.");
    // Children first: the root's baseline then holds their overviews, so any stale reason would come from the store
    for (const directory of ["ts", "lib", ""]) await writeTestOverview(repository.directory, directory, `About ${directory || "the root"}.`);
    const statusesBefore = (await readRepository(repository.directory)).files.map(({ path, status }) => ({ path, status }));

    const storeCommit = commitAll(repository.directory, "store");

    expect(git(repository.directory, "ls-files", IN_REPOSITORY_STORE_DIRECTORY)).toContain(NOTE_LOG);
    expect(await readModuleMap(repository.directory)).not.toContain(IN_REPOSITORY_STORE_DIRECTORY);
    for (const snapshot of [await readRepository(repository.directory), await readRepository(repository.directory, { commit: storeCommit })]) {
      expect(snapshot.files.map(({ path }) => path).filter(isStorePath)).toEqual([]);
      expect(snapshot.directories.map(({ path }) => path).filter(isStorePath)).toEqual([]);
      expect(snapshot.directories.flatMap(({ overview }) => overview?.stale ?? [])).toEqual([]);
    }
    const statusesAfter = (await readRepository(repository.directory)).files.map(({ path, status }) => ({ path, status }));
    expect(statusesAfter).toEqual(statusesBefore);
  });
});
