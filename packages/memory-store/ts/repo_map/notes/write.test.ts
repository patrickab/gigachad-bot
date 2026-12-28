import { afterEach, describe, expect, test } from "bun:test";
import { readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { MAX_LINE_CHARS } from "../module-map/module-lines.ts";
import { cleanUpTestWorld, commitAll, createCommittedRepository, createTemporaryDirectory, git, writeRepositoryFile } from "../module-map/test-support.ts";
import { CACHE_DIRECTORY } from "../analysis/cache.ts";
import { resolveStore } from "../store.ts";
import { RepoMapError, type Author } from "../types.ts";
import { noteStates, readNote, readNoteVersions } from "./read.ts";
import type { NoteWrite, NoteWriteResult } from "./types.ts";
import { confirmNotes, writeNote, writeNotes } from "./write.ts";

afterEach(cleanUpTestWorld);

const WRITER: Author = { role: "coder", id: "writer" };
const CONFIRMER: Author = { role: "reviewer", id: "confirmer" };

interface TestWorld {
  repositoryDir: string;
  root: string;
}

function createWorld(files: Record<string, string>): TestWorld {
  return { repositoryDir: createCommittedRepository(files).repositoryDir, root: createTemporaryDirectory() };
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

/** Whether the store holds more than the checkout record every resolve leaves and the parse cache a read may write. */
async function storeHoldsMoreThanRecord(world: TestWorld): Promise<boolean> {
  const store = await resolveStore(world.repositoryDir, { root: world.root });
  return readdirSync(store.directory).some((name) => name !== ".repo-map-checkout.json" && name !== CACHE_DIRECTORY);
}

async function storedVersionData(world: TestWorld, path: string): Promise<Record<string, unknown>[]> {
  const store = await resolveStore(world.repositoryDir, { root: world.root });
  const logText = readFileSync(join(store.directory, "notes", `${path}.jsonl`), "utf8");
  return logText.trim().split("\n").map((logLine) => JSON.parse(logLine).data);
}

const NO_TEXT = { summary: null, description: null, consumes: null, provides: null, invariants: null, state: null, facts: null };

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
    ["an empty entry", "invalid_note", (world) => noteWrite(world, "a.ts", { entry: " " })],
    ["an entry of several lines", "invalid_note", (world) => noteWrite(world, "a.ts", { entry: "one\ntwo" })],
    ["an entry longer than the line cut", "invalid_note", (world) => noteWrite(world, "a.ts", { entry: "x".repeat(MAX_LINE_CHARS + 1) })],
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
    expect(await storeHoldsMoreThanRecord(world)).toBe(false);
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

  test("answers what the next read shows, also with an import missing on disk", async () => {
    const world = createWorld(WORLD_FILES);
    rmSync(join(world.repositoryDir, "b.ts"));

    const written = await writeNote(await noteWrite(world, "a.ts"));
    expect(written.imports).toEqual(["b.ts"]);
    expect(await noteStates(world.repositoryDir, ["a.ts"], { root: world.root })).toEqual([written]);

    const confirmed = await confirmNotes({ ...world, paths: ["a.ts"], author: CONFIRMER });
    expect(await noteStates(world.repositoryDir, ["a.ts"], { root: world.root })).toEqual(confirmed);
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

describe("writeNotes", () => {
  function outcomeOf(result: NoteWriteResult): [string, string] {
    return [result.path, "entry" in result ? result.entry.status.state : (result.error as RepoMapError).code];
  }

  test("answers in the given order, stores one version per accepted note and none for a refused one", async () => {
    const world = createWorld({ ...WORLD_FILES, "c.ts": "// C.\n", "d.ts": "// D.\n" });
    const valid = await noteWrite(world, "a.ts");
    const notes = [
      await noteWrite(world, "d.ts", { contentHash: "0".repeat(64) }),
      await noteWrite(world, "b.ts"),
      { ...valid, path: "untracked.ts" },
      await noteWrite(world, "c.ts", { summary: " " }),
      valid,
    ];

    const results = await writeNotes({ repositoryDir: world.repositoryDir, root: world.root, author: WRITER, notes });

    expect(results.map(outcomeOf)).toEqual([
      ["d.ts", "content_changed"],
      ["b.ts", "current"],
      ["untracked.ts", "no_such_file"],
      ["c.ts", "invalid_note"],
      ["a.ts", "current"],
    ]);
    const versionCounts = await Promise.all(
      notes.map(async ({ path }) => (await readNoteVersions(world.repositoryDir, path, { root: world.root })).length),
    );
    expect(versionCounts).toEqual([0, 1, 0, 0, 1]);
    const [read] = await noteStates(world.repositoryDir, ["a.ts"], { root: world.root });
    expect(results.at(-1)).toEqual({ path: "a.ts", entry: read! });
  });

  test("rejects the call for an invalid author and writes nothing", async () => {
    const world = createWorld(WORLD_FILES);
    const notes = [await noteWrite(world, "a.ts"), await noteWrite(world, "b.ts")];
    const write = writeNotes({ repositoryDir: world.repositoryDir, root: world.root, author: { role: "coder", id: " " }, notes });
    expect(await errorCodeOf(write)).toBe("invalid_author");
    expect(await storeHoldsMoreThanRecord(world)).toBe(false);
  });
});

describe("writeNote of the text in force", () => {
  test("the same text, also with other surrounding whitespace, is stored as a confirmation; changed text with its text", async () => {
    const world = createWorld(WORLD_FILES);
    await writeNote(await noteWrite(world, "a.ts", { summary: "A.", facts: ["f"] }));
    const confirmed = await writeNote(await noteWrite(world, "a.ts", { summary: "  A. ", facts: [" f\t"], author: CONFIRMER }));
    await writeNote(await noteWrite(world, "a.ts", { summary: "A changed.", facts: ["f"] }));

    const stored = await storedVersionData(world, "a.ts");
    expect(stored.map((data) => data.summary)).toEqual(["A.", null, "A changed."]);
    expect(stored[1]).toMatchObject(NO_TEXT);
    expect(stored[2]).toMatchObject({ facts: ["f"] });

    expect(confirmed.note).toMatchObject({ summary: "A.", facts: ["f"], author: CONFIRMER });
    const versions = await readNoteVersions(world.repositoryDir, "a.ts", { root: world.root });
    expect(versions.map((version) => version.summary)).toEqual(["A.", "A.", "A changed."]);
    expect(versions[1]).toEqual(confirmed.note!);
  });
});

describe("the entry line", () => {
  test("is stored trimmed and read back; a later write without it answers a note without the key", async () => {
    const world = createWorld(WORLD_FILES);
    const written = await writeNote(await noteWrite(world, "a.ts", { entry: "  Backend app " }));
    expect(written.note!.entry).toBe("Backend app");
    expect((await readNote(world.repositoryDir, "a.ts", { root: world.root })).note!.entry).toBe("Backend app");

    const rewritten = await writeNote(await noteWrite(world, "a.ts"));
    expect("entry" in rewritten.note!).toBe(false);
    expect("entry" in (await readNote(world.repositoryDir, "a.ts", { root: world.root })).note!).toBe(false);
  });

  test("a confirm keeps it; a write equal with the entry is a confirmation, one differing only in it is stored with text", async () => {
    const world = createWorld(WORLD_FILES);
    await writeNote(await noteWrite(world, "a.ts", { entry: "Backend app" }));
    const [confirmed] = await confirmNotes({ repositoryDir: world.repositoryDir, root: world.root, paths: ["a.ts"], author: CONFIRMER });
    await writeNote(await noteWrite(world, "a.ts", { entry: "Backend app" }));
    await writeNote(await noteWrite(world, "a.ts", { entry: "CLI" }));

    expect(confirmed!.note!.entry).toBe("Backend app");
    const stored = await storedVersionData(world, "a.ts");
    expect(stored.map((data) => [data.summary, data.entry])).toEqual([
      ["Note of a.ts.", "Backend app"],
      [null, null],
      [null, null],
      ["Note of a.ts.", "CLI"],
    ]);
    const versions = await readNoteVersions(world.repositoryDir, "a.ts", { root: world.root });
    expect(versions.map((version) => version.entry)).toEqual(["Backend app", "Backend app", "Backend app", "CLI"]);
  });

  test("a log whose versions lack the field reads without the key", async () => {
    const world = createWorld(WORLD_FILES);
    await writeNote(await noteWrite(world, "a.ts"));
    const store = await resolveStore(world.repositoryDir, { root: world.root });
    const logFile = join(store.directory, "notes", "a.ts.jsonl");
    const lineWithoutEntry = JSON.parse(readFileSync(logFile, "utf8"));
    delete lineWithoutEntry.data.entry;
    writeFileSync(logFile, `${JSON.stringify(lineWithoutEntry)}\n`);

    const { note } = await readNote(world.repositoryDir, "a.ts", { root: world.root });
    expect(note!.summary).toBe("Note of a.ts.");
    expect("entry" in note!).toBe(false);
  });
});

describe("confirmNotes", () => {
  test("appends a line without the note's text, while the entry and a later read still give the text", async () => {
    const world = createWorld(WORLD_FILES);
    await writeNote(await noteWrite(world, "a.ts", { summary: "A.", description: "Does A.", provides: ["p"] }));

    const [entry] = await confirmNotes({ repositoryDir: world.repositoryDir, root: world.root, paths: ["a.ts"], author: CONFIRMER });

    const stored = await storedVersionData(world, "a.ts");
    expect(stored).toHaveLength(2);
    expect(stored[1]).toMatchObject({ ...NO_TEXT, author_id: CONFIRMER.id });
    expect(entry!.note).toMatchObject({ summary: "A.", description: "Does A.", provides: ["p"], author: CONFIRMER });
    const [read] = await noteStates(world.repositoryDir, ["a.ts"], { root: world.root });
    expect(read!.note).toEqual(entry!.note);
  });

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

describe("a note another worktree wrote for its own content", () => {
  /** `a.ts` noted as landed in the first checkout, then changed and noted anew in a second worktree of the same store. */
  async function createWorldWithWorktree(): Promise<{ world: TestWorld; worktree: TestWorld }> {
    const world = createWorld({ "a.ts": "// A.\n" });
    await writeNote(await noteWrite(world, "a.ts", { summary: "Landed." }));
    const worktreeDir = join(createTemporaryDirectory(), "worktree");
    git(world.repositoryDir, "worktree", "add", "-q", "-b", "task", worktreeDir);
    writeRepositoryFile(worktreeDir, "a.ts", "// A changed.\n");
    const worktree = { repositoryDir: worktreeDir, root: world.root };
    await writeNote(await noteWrite(worktree, "a.ts", { summary: "Unlanded." }));
    return { world, worktree };
  }

  const updates: [string, string, (world: TestWorld) => Promise<unknown>][] = [
    ["a confirm", "Landed.", (world) => confirmNotes({ ...world, paths: ["a.ts"], author: CONFIRMER })],
    ["a rewrite with the text read", "Landed.", async (world) => writeNote(await noteWrite(world, "a.ts", { summary: "Landed.", author: CONFIRMER }))],
    ["a rewrite with new text", "Reworded.", async (world) => writeNote(await noteWrite(world, "a.ts", { summary: "Reworded.", author: CONFIRMER }))],
  ];

  test.each(updates)("%s in the first checkout works on the version it reads and leaves the worktree's", async (_case, summary, update) => {
    const { world, worktree } = await createWorldWithWorktree();
    await update(world);

    const read = await readNote(world.repositoryDir, "a.ts", { root: world.root });
    expect(read).toMatchObject({ status: { state: "current" }, note: { summary, author: CONFIRMER } });
    const worktreeRead = await readNote(worktree.repositoryDir, "a.ts", { root: world.root });
    expect(worktreeRead).toMatchObject({ status: { state: "current" }, note: { summary: "Unlanded.", author: WRITER } });
  });
});

describe("a carried note", () => {
  /** `old.ts` noted with text, then moved to `new.ts` with unchanged content and committed. */
  async function createMovedWorld(): Promise<TestWorld> {
    const world = createWorld({ "old.ts": "// Old.\n" });
    await writeNote(await noteWrite(world, "old.ts", { summary: "Moved.", provides: ["p"] }));
    git(world.repositoryDir, "mv", "old.ts", "new.ts");
    commitAll(world.repositoryDir, "move");
    return world;
  }

  async function logTextOf(world: TestWorld, path: string): Promise<string> {
    const store = await resolveStore(world.repositoryDir, { root: world.root });
    return readFileSync(join(store.directory, "notes", `${path}.jsonl`), "utf8");
  }

  test("a confirm stores the carried text under the new path and leaves the earlier log untouched", async () => {
    const world = await createMovedWorld();
    const earlierLog = await logTextOf(world, "old.ts");
    const earlierVersions = await readNoteVersions(world.repositoryDir, "old.ts", { root: world.root });

    const [entry] = await confirmNotes({ repositoryDir: world.repositoryDir, root: world.root, paths: ["new.ts"], author: CONFIRMER });
    expect(entry!.status).toEqual({ state: "current" });
    expect("carriedFrom" in entry!).toBe(false);
    expect(entry!.note).toMatchObject({ summary: "Moved.", provides: ["p"], author: CONFIRMER });

    const stored = await storedVersionData(world, "new.ts");
    expect(stored).toHaveLength(1);
    expect(stored[0]).toMatchObject({ summary: "Moved.", provides: ["p"], author_id: CONFIRMER.id });

    const [read] = await noteStates(world.repositoryDir, ["new.ts"], { root: world.root });
    expect(read).toEqual(entry!);
    expect(await readNoteVersions(world.repositoryDir, "old.ts", { root: world.root })).toEqual(earlierVersions);
    expect(await logTextOf(world, "old.ts")).toBe(earlierLog);
  });

  test("a write stores its own text under the new path", async () => {
    const world = await createMovedWorld();
    const entry = await writeNote(await noteWrite(world, "new.ts", { summary: "Rewritten." }));
    expect("carriedFrom" in entry).toBe(false);
    expect((await storedVersionData(world, "new.ts")).map((data) => data.summary)).toEqual(["Rewritten."]);
    const [read] = await noteStates(world.repositoryDir, ["new.ts"], { root: world.root });
    expect(read!.note!.summary).toBe("Rewritten.");
  });

  test("a confirm of a path with neither an own nor a carried note is still no_note", async () => {
    const world = await createMovedWorld();
    writeRepositoryFile(world.repositoryDir, "fresh.ts", "// Fresh.\n");
    commitAll(world.repositoryDir, "fresh");
    const confirm = { repositoryDir: world.repositoryDir, root: world.root, paths: ["fresh.ts"], author: CONFIRMER };
    expect(await errorCodeOf(confirmNotes(confirm))).toBe("no_note");
  });
});
