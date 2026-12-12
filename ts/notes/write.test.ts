import { afterEach, describe, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { MAX_LINE_CHARS } from "../module-map/module-lines.ts";
import { cleanUpTestWorld, commitAll, createRepository, createTemporaryDirectory, writeRepositoryFile } from "../module-map/test-support.ts";
import { resolveStore } from "../store.ts";
import { RepoMapError, type Author } from "../types.ts";
import { noteStates, readNote, readNoteVersions } from "./read.ts";
import type { NoteWrite } from "./types.ts";
import { confirmNotes, writeNote } from "./write.ts";

afterEach(cleanUpTestWorld);

const WRITER: Author = { role: "coder", id: "writer" };
const CONFIRMER: Author = { role: "reviewer", id: "confirmer" };

interface TestWorld {
  repositoryDir: string;
  root: string;
}

/** A repository holding `files`, committed, with its own empty memory-store root. */
function createWorld(files: Record<string, string>): TestWorld {
  const repositoryDir = createRepository();
  for (const [path, content] of Object.entries(files)) writeRepositoryFile(repositoryDir, path, content);
  commitAll(repositoryDir, "first");
  return { repositoryDir, root: createTemporaryDirectory() };
}

/** A valid write of `path` against its content now; `overrides` replace any part. */
async function noteWrite(world: TestWorld, path: string, overrides: Partial<NoteWrite> = {}): Promise<NoteWrite> {
  const { contentHash } = await readNote(world.repositoryDir, path, { root: world.root });
  return {
    repositoryDir: world.repositoryDir,
    root: world.root,
    path,
    contentHash: contentHash!,
    author: WRITER,
    summary: `Note of ${path}.`,
    description: "",
    consumes: [],
    provides: [],
    ...overrides,
  };
}

async function errorCodeOf(promise: Promise<unknown>): Promise<string> {
  const error = await promise.catch((caught: unknown) => caught);
  expect(error).toBeInstanceOf(RepoMapError);
  return (error as RepoMapError).code;
}

async function storeExists(world: TestWorld): Promise<boolean> {
  const store = await resolveStore(world.repositoryDir, { root: world.root });
  return existsSync(store.directory);
}

const WORLD_FILES = {
  "a.ts": 'import "./b";\n',
  "b.ts": "// B.\n",
  "a.test.ts": "// Test.\n",
  "vendor/lib.ts": "// Vendored.\n",
  ".repomapignore": "vendor/\n",
};

describe("writeNote", () => {
  const refusals: [string, string, (world: TestWorld) => Promise<NoteWrite>][] = [
    ["an author with an empty id", "invalid_author", (world) => noteWrite(world, "a.ts", { author: { role: "coder", id: " " } })],
    ["an empty summary", "invalid_note", (world) => noteWrite(world, "a.ts", { summary: "  " })],
    ["a summary of several lines", "invalid_note", (world) => noteWrite(world, "a.ts", { summary: "one\ntwo" })],
    ["a summary longer than the line cut", "invalid_note", (world) => noteWrite(world, "a.ts", { summary: "x".repeat(MAX_LINE_CHARS + 1) })],
    ["an empty list line", "invalid_note", (world) => noteWrite(world, "a.ts", { consumes: ["b.ts", " "] })],
    ["a list line of several lines", "invalid_note", (world) => noteWrite(world, "a.ts", { facts: ["one\ntwo"] })],
    ["an untracked path", "no_such_file", async (world) => ({ ...(await noteWrite(world, "a.ts")), path: "untracked.ts" })],
    ["a test file", "no_such_file", async (world) => ({ ...(await noteWrite(world, "a.ts")), path: "a.test.ts" })],
    ["an excluded file", "no_such_file", async (world) => ({ ...(await noteWrite(world, "a.ts")), path: "vendor/lib.ts" })],
    ["a content hash that is not the file's", "content_changed", (world) => noteWrite(world, "a.ts", { contentHash: "0".repeat(64) })],
    [
      "a content hash read before the file changed",
      "content_changed",
      async (world) => {
        const write = await noteWrite(world, "a.ts");
        writeRepositoryFile(world.repositoryDir, "a.ts", "// Changed.\n");
        return write;
      },
    ],
  ];

  test.each(refusals)("refuses %s with %s and leaves the store untouched", async (_case, code, buildWrite) => {
    const world = createWorld(WORLD_FILES);
    const write = await buildWrite(world);
    expect(await errorCodeOf(writeNote(write))).toBe(code);
    expect(await storeExists(world)).toBe(false);
  });

  test("stores the trimmed text against the hash readNote gave and answers a current entry", async () => {
    const world = createWorld(WORLD_FILES);
    const write = await noteWrite(world, "a.ts", { summary: "  A. ", description: "\n Does A.\n", consumes: [" b.ts "] });

    const entry = await writeNote(write);
    expect(entry.status).toEqual({ state: "current" });
    expect(entry.imports).toEqual(["b.ts"]);

    const [stored] = await readNoteVersions(world.repositoryDir, "a.ts", { root: world.root });
    expect(stored).toMatchObject({ summary: "A.", description: "Does A.", consumes: ["b.ts"], provides: [], invariants: [], state: [], facts: [] });
    expect(entry.note).toEqual(stored!);
  });

  test("a second write keeps the first readable with its own author and time", async () => {
    const world = createWorld(WORLD_FILES);
    await writeNote(await noteWrite(world, "a.ts", { summary: "First." }));
    await writeNote(await noteWrite(world, "a.ts", { summary: "Second.", author: CONFIRMER }));

    const [first, second] = await readNoteVersions(world.repositoryDir, "a.ts", { root: world.root });
    expect([first!.summary, first!.author]).toEqual(["First.", WRITER]);
    expect([second!.summary, second!.author]).toEqual(["Second.", CONFIRMER]);
    expect(first!.version).not.toBe(second!.version);
    expect(Date.parse(first!.time)).toBeLessThanOrEqual(Date.parse(second!.time));
  });
});

describe("confirmNotes", () => {
  test("turns a stale and a check note current in one call, text unchanged, a new version by the confirmer", async () => {
    const world = createWorld({ "a.ts": 'import "./b";\n', "b.ts": "// B.\n" });
    await writeNote(await noteWrite(world, "a.ts"));
    await writeNote(await noteWrite(world, "b.ts"));
    writeRepositoryFile(world.repositoryDir, "b.ts", "// B changed.\n");
    const before = await noteStates(world.repositoryDir, ["a.ts", "b.ts"], { root: world.root });
    expect(before.map((entry) => entry.status.state)).toEqual(["check", "stale"]);

    const confirm = { repositoryDir: world.repositoryDir, root: world.root, paths: ["b.ts", "a.ts"], author: CONFIRMER };
    const entries = await confirmNotes(confirm);
    expect(entries.map((entry) => [entry.path, entry.status.state])).toEqual([
      ["a.ts", "current"],
      ["b.ts", "current"],
    ]);

    const after = await noteStates(world.repositoryDir, ["a.ts", "b.ts"], { root: world.root });
    expect(after.map((entry) => entry.status.state)).toEqual(["current", "current"]);
    for (const path of ["a.ts", "b.ts"]) {
      const [written, confirmed] = await readNoteVersions(world.repositoryDir, path, { root: world.root });
      expect(confirmed!.summary).toBe(written!.summary);
      expect(confirmed!.version).not.toBe(written!.version);
      expect(confirmed!.author).toEqual(CONFIRMER);
    }
  });

  test.each([
    ["a path without note", "b.ts", "no_note"],
    ["a path outside the tree", "a.test.ts", "no_such_file"],
  ])("fails on %s with its code and writes none of the other paths", async (_case, failingPath, code) => {
    const world = createWorld(WORLD_FILES);
    await writeNote(await noteWrite(world, "a.ts"));

    const confirm = { repositoryDir: world.repositoryDir, root: world.root, paths: ["a.ts", failingPath], author: CONFIRMER };
    expect(await errorCodeOf(confirmNotes(confirm))).toBe(code);
    expect(await readNoteVersions(world.repositoryDir, "a.ts", { root: world.root })).toHaveLength(1);
  });
});
