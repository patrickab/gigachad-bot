import { afterEach, describe, expect, test } from "bun:test";
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import { Log, line, record } from "memory-store";
import { cleanUpTestWorld, commitAll, createRepository, createTemporaryDirectory, git, writeRepositoryFile } from "./module-map/test-support.ts";
import { appendOverview, latestOverviews, type Baseline } from "./pages/overviews.ts";
import { readStoreLog, resolveStore, type ResolvedStore } from "./store.ts";
import { RepoMapError, type Author } from "./types.ts";

afterEach(cleanUpTestWorld);

const STORE = "repo";
const noteVersion = record("note", { describe: "A test note version", fields: { summary: line() } });
const author: Author = { role: "coder", id: "c-1" };
const emptyBaseline: Baseline = { files: {}, children: {} };

function outsideStore(): ResolvedStore {
  const root = createTemporaryDirectory();
  return { store: STORE, root, directory: join(root, STORE), inRepository: false };
}

function writeStoreFile(path: string, content: string): void {
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, content);
}

async function expectRefusal(promise: Promise<unknown>, code: RepoMapError["code"], file: string): Promise<void> {
  const error = await promise.catch((caught: unknown) => caught);
  expect(error).toBeInstanceOf(RepoMapError);
  expect((error as RepoMapError).code).toBe(code);
  expect((error as RepoMapError).message).toContain(file);
}

describe("resolveStore", () => {
  test("names the primary checkout's store from itself, a subdirectory and a linked worktree, and creates nothing", async () => {
    const repositoryDir = createRepository();
    writeRepositoryFile(repositoryDir, "sub/a.txt", "a\n");
    commitAll(repositoryDir, "first");
    const worktree = join(createTemporaryDirectory(), "linked-tree");
    git(repositoryDir, "worktree", "add", "-q", worktree);
    const root = createTemporaryDirectory();
    const storeName = basename(repositoryDir);

    for (const directory of [repositoryDir, join(repositoryDir, "sub"), worktree]) {
      expect(await resolveStore(directory, { root })).toEqual({ store: storeName, root, directory: join(root, storeName), inRepository: false });
    }
    expect(readdirSync(root)).toEqual([]);
  });

  test("answers the given store and root", async () => {
    const repositoryDir = createRepository();
    const root = createTemporaryDirectory();

    expect(await resolveStore(repositoryDir, { store: STORE, root })).toEqual({ store: STORE, root, directory: join(root, STORE), inRepository: false });
    expect(readdirSync(root)).toEqual([]);
  });
});

/** Make the checkout at `topLevel` initialised as `repo-map init` would: its marker file is what decides. */
function initialiseCheckout(topLevel: string): void {
  writeRepositoryFile(topLevel, ".repo-map/.gitignore", "*\n!*.jsonl\n");
}

/** Every path under `directory`, to show that a call created nothing. */
const entriesUnder = (directory: string): string[] => readdirSync(directory, { recursive: true }).map(String).sort();

async function withoutMemoryStoreRoot<T>(run: () => Promise<T>): Promise<T> {
  const memoryStoreRoot = process.env.MEMORY_STORE_ROOT;
  delete process.env.MEMORY_STORE_ROOT;
  try {
    return await run();
  } finally {
    if (memoryStoreRoot !== undefined) process.env.MEMORY_STORE_ROOT = memoryStoreRoot;
  }
}

describe("resolveStore of an initialised checkout", () => {
  test("answers <top-level>/.repo-map from the top-level and a subdirectory, whatever the options, and creates nothing", async () => {
    const repositoryDir = createRepository();
    writeRepositoryFile(repositoryDir, "sub/a.txt", "a\n");
    initialiseCheckout(repositoryDir);
    const root = createTemporaryDirectory();
    const inRepositoryStore = { store: ".repo-map", root: repositoryDir, directory: join(repositoryDir, ".repo-map"), inRepository: true };
    const checkoutBefore = entriesUnder(repositoryDir);

    for (const directory of [repositoryDir, join(repositoryDir, "sub")]) {
      expect(await resolveStore(directory, { store: STORE, root })).toEqual(inRepositoryStore);
      expect(await withoutMemoryStoreRoot(() => resolveStore(directory))).toEqual(inRepositoryStore);
    }
    expect(entriesUnder(repositoryDir)).toEqual(checkoutBefore);
    expect(readdirSync(root)).toEqual([]);
  });

  test("a .repo-map directory without the marker file is not initialised", async () => {
    const repositoryDir = createRepository();
    writeRepositoryFile(repositoryDir, ".repo-map/notes/a.txt.jsonl", "");
    const root = createTemporaryDirectory();
    const storeName = basename(repositoryDir);

    expect(await resolveStore(repositoryDir, { root })).toEqual({ store: storeName, root, directory: join(root, storeName), inRepository: false });
  });

  test("a linked worktree resolves by its own files", async () => {
    const repositoryDir = createRepository();
    writeRepositoryFile(repositoryDir, "a.txt", "a\n");
    commitAll(repositoryDir, "first");
    const plainWorktree = join(createTemporaryDirectory(), "plain-tree");
    const initialisedWorktree = join(createTemporaryDirectory(), "initialised-tree");
    git(repositoryDir, "worktree", "add", "-q", plainWorktree);
    git(repositoryDir, "worktree", "add", "-q", initialisedWorktree);
    initialiseCheckout(repositoryDir);
    initialiseCheckout(initialisedWorktree);
    const root = createTemporaryDirectory();
    const storeName = basename(repositoryDir);

    expect(await resolveStore(initialisedWorktree, { root })).toEqual({
      store: ".repo-map",
      root: initialisedWorktree,
      directory: join(initialisedWorktree, ".repo-map"),
      inRepository: true,
    });
    expect(await resolveStore(plainWorktree, { root })).toEqual({ store: storeName, root, directory: join(root, storeName), inRepository: false });
    expect(existsSync(join(plainWorktree, ".repo-map"))).toBe(false);
    expect(readdirSync(root)).toEqual([]);
  });
});

describe("readStoreLog", () => {
  test("answers the items of a well-formed log and nothing for a missing file", async () => {
    const log = new Log(noteVersion, join(createTemporaryDirectory(), "notes", "ts", "a.ts.jsonl"), {});
    expect(await readStoreLog(log)).toEqual([]);

    await log.add({ summary: "first" }, "coder:c-1");
    await log.add({ summary: "second" }, "coder:c-1");

    expect((await readStoreLog(log)).map((item) => item.summary)).toEqual(["first", "second"]);
  });

  const damagedLogs = [
    { name: "a conflict marker line", code: "store_conflict", damage: "<<<<<<< HEAD\n" },
    { name: "a separator marker line", code: "store_conflict", damage: "=======\n" },
    { name: "a line that is no JSON", code: "store_malformed", damage: "not json\n" },
    { name: "a JSON line that is no object", code: "store_malformed", damage: "[1, 2]\n" },
  ] as const;

  for (const { name, code, damage } of damagedLogs) {
    test(`a note-style log holding ${name} fails with ${code} and stays byte for byte`, async () => {
      const file = join(createTemporaryDirectory(), "notes", "ts", "a.ts.jsonl");
      const log = new Log(noteVersion, file, {});
      await log.add({ summary: "first" }, "coder:c-1");
      const damaged = `${readFileSync(file, "utf8")}${damage}`;
      writeStoreFile(file, damaged);

      await expectRefusal(readStoreLog(log), code, file);
      expect(readFileSync(file, "utf8")).toBe(damaged);
    });

    test(`overviews.jsonl holding ${name} fails latestOverviews with ${code} and stays byte for byte`, async () => {
      const store = outsideStore();
      const file = join(store.directory, "overviews.jsonl");
      const wellFormedLine = JSON.stringify({ seq: 1, at: "2025-01-01T00:00:00.000Z", by: "coder:c-1", op: "add", id: "overview-1", data: { directory: "" } });
      const damaged = `${wellFormedLine}\n${damage}`;
      writeStoreFile(file, damaged);

      await expectRefusal(latestOverviews(store, [""]), code, file);
      expect(readFileSync(file, "utf8")).toBe(damaged);
    });

    test(`a directory's own overview log holding ${name} fails the read and the append with ${code} and stays byte for byte`, async () => {
      const store = outsideStore();
      const first = await appendOverview(store, { directory: "ts", base: null, author, text: "first", baseline: emptyBaseline });
      const file = join(store.directory, "overviews", "ts.jsonl");
      const damaged = `${readFileSync(file, "utf8")}${damage}`;
      writeStoreFile(file, damaged);
      const base = first.ok ? first.stored.version : null;

      await expectRefusal(latestOverviews(store, ["ts"]), code, file);
      await expectRefusal(appendOverview(store, { directory: "ts", base, author, text: "second", baseline: emptyBaseline }), code, file);
      expect(readFileSync(file, "utf8")).toBe(damaged);
    });
  }
});
