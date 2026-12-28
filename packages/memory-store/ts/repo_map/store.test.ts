/** Tests of the store: which one a repository resolves to, the known repositories and the refusal of damaged logs. */
import { afterEach, describe, expect, test } from "bun:test";
import { existsSync, mkdirSync, readdirSync, readFileSync, realpathSync, renameSync, rmSync, statSync, writeFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import { Log, line, record } from "../index.ts";
import { isMemoryStore, LOCKS_DIR } from "../plugin-kit.ts";
import {
  cleanUpTestWorld,
  commitAll,
  createRepository,
  createTemporaryDirectory,
  git,
  setTestEnvironment,
  writeRepositoryFile,
} from "./module-map/test-support.ts";
import { overviewVersions } from "./pages/overviews.ts";
import { appendToStoreLog, listRepositories, prepareStoreForAppend, readStoreLog, resolveStore, type ResolvedStore } from "./store.ts";

afterEach(cleanUpTestWorld);

const STORE = "repo";
const noteVersion = record("note", { describe: "A test note version", fields: { summary: line() } });

function outsideStore(): ResolvedStore {
  const root = createTemporaryDirectory();
  return { store: STORE, root, directory: join(root, STORE) };
}

function writeStoreFile(path: string, content: string): void {
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, content);
}

/** A refusal of a damaged log, naming `place` in its message. */
function malformedStoreError(place: string) {
  return { code: "store_malformed", message: expect.stringContaining(place) };
}

/** Every file under `directory` with its content, to show that a call changed nothing. */
function contentsUnder(directory: string): Record<string, string> {
  const paths = readdirSync(directory, { recursive: true }).map(String).sort();
  const files = paths.filter((path) => statSync(join(directory, path)).isFile());
  return Object.fromEntries(files.map((path) => [path, readFileSync(join(directory, path), "utf8")]));
}

const CHECKOUT_RECORD_FILE = ".repo-map-checkout.json";

function writeCheckoutRecord(storeDirectory: string, checkoutDir: string): void {
  writeStoreFile(join(storeDirectory, CHECKOUT_RECORD_FILE), `${JSON.stringify({ checkoutDir })}\n`);
}

function readCheckoutRecord(storeDirectory: string): string {
  return readFileSync(join(storeDirectory, CHECKOUT_RECORD_FILE), "utf8");
}

/** The paths under the store root when it holds nothing but `store`'s checkout record. */
function onlyCheckoutRecord(store: string): string[] {
  return [store, join(store, CHECKOUT_RECORD_FILE)];
}

function filesUnder(root: string): string[] {
  return readdirSync(root, { recursive: true }).map(String).sort();
}

describe("resolveStore", () => {
  test("names the primary checkout's store under the given or default root from itself, a subdirectory and a linked worktree, writing only its checkout record", async () => {
    const repositoryDir = createRepository();
    writeRepositoryFile(repositoryDir, "sub/a.txt", "a\n");
    commitAll(repositoryDir, "first");
    const worktree = join(createTemporaryDirectory(), "linked-tree");
    git(repositoryDir, "worktree", "add", "-q", worktree);
    const checkoutsBefore = [contentsUnder(repositoryDir), contentsUnder(worktree)];
    const root = createTemporaryDirectory();
    const defaultRoot = createTemporaryDirectory();
    setTestEnvironment("MEMORY_STORE_ROOT", defaultRoot);
    const storeName = basename(repositoryDir);

    for (const directory of [repositoryDir, join(repositoryDir, "sub"), worktree]) {
      expect(await resolveStore(directory, { root })).toEqual({ store: storeName, root, directory: join(root, storeName) });
      expect(await resolveStore(directory)).toEqual({ store: storeName, root: undefined, directory: join(defaultRoot, storeName) });
      expect(readCheckoutRecord(join(root, storeName))).toBe(`${JSON.stringify({ checkoutDir: realpathSync(repositoryDir) })}\n`);
    }
    expect([contentsUnder(repositoryDir), contentsUnder(worktree)]).toEqual(checkoutsBefore);
    expect(filesUnder(root)).toEqual(onlyCheckoutRecord(storeName));
    expect(filesUnder(defaultRoot)).toEqual(onlyCheckoutRecord(storeName));
    expect(statSync(join(root, storeName)).mode & 0o777).toBe(0o700);
    expect(statSync(join(root, storeName, CHECKOUT_RECORD_FILE)).mode & 0o777).toBe(0o600);
  });

  test("answers the given store and root", async () => {
    const repositoryDir = createRepository();
    const root = createTemporaryDirectory();

    expect(await resolveStore(repositoryDir, { store: STORE, root })).toEqual({ store: STORE, root, directory: join(root, STORE) });
    expect(filesUnder(root)).toEqual(onlyCheckoutRecord(STORE));
  });

  test("does not rewrite an unchanged record and replaces one naming another checkout", async () => {
    const repositoryDir = createRepository();
    const root = createTemporaryDirectory();
    const storeDirectory = join(root, STORE);
    await resolveStore(repositoryDir, { store: STORE, root });
    const recordFile = join(storeDirectory, CHECKOUT_RECORD_FILE);
    const recordBefore = statSync(recordFile);

    await resolveStore(repositoryDir, { store: STORE, root });
    const recordAfter = statSync(recordFile);
    expect([recordAfter.ino, recordAfter.mtimeMs]).toEqual([recordBefore.ino, recordBefore.mtimeMs]);

    writeCheckoutRecord(storeDirectory, "/moved/elsewhere");
    await resolveStore(repositoryDir, { store: STORE, root });
    expect(readCheckoutRecord(storeDirectory)).toBe(`${JSON.stringify({ checkoutDir: realpathSync(repositoryDir) })}\n`);
  });

  test("resolves a store whose checkout cannot be recorded, outside git or without a store directory, and tells the reason", async () => {
    const outsideGit = createTemporaryDirectory();
    const root = createTemporaryDirectory();
    const resolvedOutsideGit = await resolveStore(outsideGit, { store: STORE, root });
    expect(resolvedOutsideGit).toMatchObject({ store: STORE, root, directory: join(root, STORE) });
    expect(resolvedOutsideGit.recordFailure?.message).toContain(outsideGit);
    expect(readdirSync(root)).toEqual([]);

    const repositoryDir = createRepository();
    writeFileSync(join(root, STORE), "a file where the store directory belongs\n");
    const resolvedWithoutDirectory = await resolveStore(repositoryDir, { store: STORE, root });
    expect(resolvedWithoutDirectory).toMatchObject({ store: STORE, root, directory: join(root, STORE) });
    expect(resolvedWithoutDirectory.recordFailure?.message).toContain(join(root, STORE));
    expect(readdirSync(root)).toEqual([STORE]);
    expect(statSync(join(root, STORE)).isFile()).toBe(true);
  });
});

describe("listRepositories", () => {
  test("lists recorded stores sorted by name with their availability, skips the others and writes nothing", async () => {
    const root = createTemporaryDirectory();
    const available = createRepository();
    const removed = createRepository();
    const noLongerGit = createRepository();
    for (const [store, repositoryDir] of [["b", available], ["a", removed], ["B", noLongerGit]] as const) {
      await resolveStore(repositoryDir, { store, root });
    }
    const removedCheckoutDir = realpathSync(removed);
    const noLongerGitCheckoutDir = realpathSync(noLongerGit);
    rmSync(removed, { recursive: true, force: true });
    renameSync(join(noLongerGit, ".git"), join(noLongerGit, "former-git"));
    mkdirSync(join(root, "user"));
    writeStoreFile(join(root, "user", "memory.jsonl"), "{}\n");
    writeStoreFile(join(root, "damaged", CHECKOUT_RECORD_FILE), "{not json\n");
    writeStoreFile(join(root, "nested", "inner", CHECKOUT_RECORD_FILE), `${JSON.stringify({ checkoutDir: available })}\n`);
    const rootBefore = contentsUnder(root);

    expect(await listRepositories({ root })).toEqual([
      { name: "B", checkoutDir: noLongerGitCheckoutDir, isAvailable: false },
      { name: "a", checkoutDir: removedCheckoutDir, isAvailable: false },
      { name: "b", checkoutDir: realpathSync(available), isAvailable: true },
    ]);
    expect(contentsUnder(root)).toEqual(rootBefore);
  });

  test("lists nothing for a missing root and creates it not", async () => {
    const root = join(createTemporaryDirectory(), "missing");
    expect(await listRepositories({ root })).toEqual([]);
    expect(existsSync(root)).toBe(false);
  });
});

describe("prepareStoreForAppend", () => {
  test("creates a missing store and leaves the root's shared lock alone once it exists", async () => {
    const store = outsideStore();
    await prepareStoreForAppend(store);
    expect(await isMemoryStore(store.directory)).toBe(true);

    const locksDirectory = join(store.root!, LOCKS_DIR);
    rmSync(locksDirectory, { recursive: true });
    await prepareStoreForAppend(store);
    expect(existsSync(locksDirectory)).toBe(false);
  });
});

describe("appendToStoreLog", () => {
  test("refuses a damaged log with store_malformed naming file and line and leaves the file as it was", async () => {
    const store = outsideStore();
    const file = join(store.directory, "notes", "a.ts.jsonl");
    const log = new Log(noteVersion, file, {});
    const append = (summary: string) => appendToStoreLog(store, log, () => [{ op: "add", data: { summary } }], "coder:c-1");
    await append("first");
    const damaged = `${readFileSync(file, "utf8")}not json\n`;
    writeStoreFile(file, damaged);

    await expect(append("second")).rejects.toMatchObject(malformedStoreError(`${file} line 2`));
    expect(readFileSync(file, "utf8")).toBe(damaged);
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

  test("skips an unterminated last line that does not parse, but not a damaged middle line", async () => {
    const file = join(createTemporaryDirectory(), "notes", "ts", "a.ts.jsonl");
    const log = new Log(noteVersion, file, {});
    await log.add({ summary: "first" }, "coder:c-1");
    const wellFormed = readFileSync(file, "utf8");

    writeStoreFile(file, `${wellFormed}{"seq": 2, "op": "ad`);
    expect((await readStoreLog(log)).map((item) => item.summary)).toEqual(["first"]);

    writeStoreFile(file, `${wellFormed}{"seq": 2, "op": "ad\n${wellFormed}`);
    await expect(readStoreLog(log)).rejects.toMatchObject(malformedStoreError(file));
  });

  test("reads a log holding remove, purge and event lines, but fails on an object lacking op or seq", async () => {
    const file = join(createTemporaryDirectory(), "notes", "ts", "a.ts.jsonl");
    const log = new Log(noteVersion, file, {});
    const removed = await log.add({ summary: "removed" }, "coder:c-1");
    const purged = await log.add({ summary: "purged" }, "coder:c-1");
    await log.add({ summary: "kept" }, "coder:c-1");
    await log.remove(removed.id as string, "coder:c-1", "outdated");
    await log.purge(purged.id as string, "coder:c-1");
    await log.event({ notice: "checked" }, "coder:c-1");
    const wellFormed = readFileSync(file, "utf8");

    expect((await readStoreLog(log)).map((item) => item.summary)).toEqual(["kept"]);

    const eventLine = JSON.parse(wellFormed.trim().split("\n").at(-1)!) as Record<string, unknown>;
    for (const field of ["op", "seq"]) {
      const { [field]: _dropped, ...lacking } = eventLine;
      writeStoreFile(file, `${wellFormed}${JSON.stringify(lacking)}\n`);
      await expect(readStoreLog(log)).rejects.toMatchObject(malformedStoreError(file));
    }
  });

  const damagedLogs = [
    { name: "git conflict marker lines", damage: "<<<<<<< HEAD\n=======\n>>>>>>> other\n" },
    { name: "a line that is no JSON", damage: "not json\n" },
    { name: "a JSON line that is no object", damage: "[1, 2]\n" },
    { name: "a JSON object lacking the action fields", damage: "{}\n" },
  ];

  for (const { name, damage } of damagedLogs) {
    test(`a note-style log holding ${name} fails with store_malformed and stays byte for byte`, async () => {
      const file = join(createTemporaryDirectory(), "notes", "ts", "a.ts.jsonl");
      const log = new Log(noteVersion, file, {});
      await log.add({ summary: "first" }, "coder:c-1");
      const damaged = `${readFileSync(file, "utf8")}${damage}`;
      writeStoreFile(file, damaged);

      await expect(readStoreLog(log)).rejects.toMatchObject(malformedStoreError(file));
      expect(readFileSync(file, "utf8")).toBe(damaged);
    });

    test(`overviews.jsonl holding ${name} fails overviewVersions with store_malformed and stays byte for byte`, async () => {
      const store = outsideStore();
      const file = join(store.directory, "overviews.jsonl");
      const wellFormedLine = JSON.stringify({ seq: 1, at: "2025-01-01T00:00:00.000Z", by: "coder:c-1", op: "add", id: "overview-1", data: { directory: "" } });
      const damaged = `${wellFormedLine}\n${damage}`;
      writeStoreFile(file, damaged);

      await expect(overviewVersions(store, [""])).rejects.toMatchObject(malformedStoreError(file));
      expect(readFileSync(file, "utf8")).toBe(damaged);
    });
  }
});
