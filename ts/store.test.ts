import { afterEach, describe, expect, test } from "bun:test";
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import { Log, line, record } from "memory-store";
import { cleanUpTestWorld, commitAll, createRepository, createTemporaryDirectory, git, writeRepositoryFile } from "./module-map/test-support.ts";
import { latestOverviews } from "./pages/overviews.ts";
import { readStoreLog, resolveStore } from "./store.ts";
import { RepoMapError } from "./types.ts";

afterEach(cleanUpTestWorld);

const STORE = "repo";
const noteVersion = record("note", { describe: "A test note version", fields: { summary: line() } });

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
      const root = createTemporaryDirectory();
      const file = join(root, STORE, "overviews.jsonl");
      const wellFormedLine = JSON.stringify({ seq: 1, at: "2025-01-01T00:00:00.000Z", by: "coder:c-1", op: "add", id: "overview-1", data: { directory: "" } });
      const damaged = `${wellFormedLine}\n${damage}`;
      writeStoreFile(file, damaged);

      await expectRefusal(latestOverviews({ store: STORE, root }), code, file);
      expect(readFileSync(file, "utf8")).toBe(damaged);
    });
  }
});
