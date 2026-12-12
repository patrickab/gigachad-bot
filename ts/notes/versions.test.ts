import { afterEach, describe, expect, test } from "bun:test";
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { cleanUpTestWorld, createRepository, createTemporaryDirectory, writeRepositoryFile } from "../module-map/test-support.ts";
import { resolveStore, type ResolvedStore } from "../store.ts";
import { RepoMapError } from "../types.ts";
import { appendNote, latestNotes, noteVersions, type NoteAppend, type NoteContent } from "./versions.ts";

afterEach(cleanUpTestWorld);

const STORE = "repo";

function temporaryStore(): ResolvedStore {
  const root = createTemporaryDirectory();
  return { store: STORE, root, directory: join(root, STORE), inRepository: false };
}

function noteContent(summary: string): NoteContent {
  return { summary, description: `About ${summary}.`, consumes: ["input"], provides: ["output"], invariants: [], state: ["s"], facts: ["f"] };
}

function noteAppend(path: string, summary: string, authorId = "a1"): NoteAppend {
  return {
    path,
    content: noteContent(summary),
    author: { role: "coder", id: authorId },
    baseline: { content: `hash-of-${summary}`, imports: { "lib/b.ts": "hash-b" } },
  };
}

function writeStoreFile(path: string, content: string): void {
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, content);
}

describe("note versions", () => {
  test("come back oldest first with text, author, time and distinct ids; the latest wins", async () => {
    const store = temporaryStore();
    const first = await appendNote(store, noteAppend("src/a.ts", "first", "a1"));
    const second = await appendNote(store, noteAppend("src/a.ts", "second", "a2"));

    const versions = await noteVersions(store, "src/a.ts");
    expect(versions).toEqual([first, second]);
    expect(versions.map((stored) => stored.note.summary)).toEqual(["first", "second"]);
    expect(second.note).toMatchObject({ ...noteContent("second"), author: { role: "coder", id: "a2" } });
    expect(second.baseline).toEqual(noteAppend("src/a.ts", "second").baseline);
    expect(Number.isNaN(Date.parse(second.note.time))).toBe(false);
    expect(first.note.version).not.toBe(second.note.version);
    expect((await latestNotes(store, ["src/a.ts"])).get("src/a.ts")).toEqual(second);
  });

  test("an append for one file changes that file's log only", async () => {
    const store = temporaryStore();
    await appendNote(store, noteAppend("src/a.ts", "a"));
    await appendNote(store, noteAppend("src/b.ts", "b"));
    const overviewsFile = join(store.directory, "overviews.jsonl");
    writeFileSync(overviewsFile, "");
    const otherLog = join(store.directory, "notes", "src", "b.ts.jsonl");
    const otherBefore = readFileSync(otherLog);
    const overviewsBefore = readFileSync(overviewsFile);

    await appendNote(store, noteAppend("src/a.ts", "a again"));

    expect(readFileSync(otherLog)).toEqual(otherBefore);
    expect(readFileSync(overviewsFile)).toEqual(overviewsBefore);
    expect(await noteVersions(store, "src/a.ts")).toHaveLength(2);
  });

  test("a read of paths without note answers nothing and creates nothing", async () => {
    const store = temporaryStore();
    expect(await latestNotes(store, ["src/a.ts", "b.py"])).toEqual(new Map());
    expect(await noteVersions(store, "src/a.ts")).toEqual([]);
    expect(readdirSync(store.root as string)).toEqual([]);
  });

  test.each([
    ["store_conflict", "<<<<<<< HEAD\n"],
    ["store_malformed", "not json\n"],
  ] as const)("a note log that is broken fails the read with %s", async (code, brokenLine) => {
    const store = temporaryStore();
    await appendNote(store, noteAppend("src/a.ts", "a"));
    const log = join(store.directory, "notes", "src", "a.ts.jsonl");
    writeStoreFile(log, readFileSync(log, "utf8") + brokenLine);

    for (const read of [noteVersions(store, "src/a.ts"), latestNotes(store, ["src/a.ts"])]) {
      const error = await read.catch((caught: unknown) => caught);
      expect(error).toBeInstanceOf(RepoMapError);
      expect((error as RepoMapError).code).toBe(code);
    }
  });
});

describe("the store an append creates", () => {
  test("an append into an in-repository store creates the file's log and nothing else in the checkout, and reads back", async () => {
    const repositoryDir = createRepository();
    writeRepositoryFile(repositoryDir, ".repo-map/.gitignore", "*\n!*.jsonl\n");
    const store = await resolveStore(repositoryDir);

    const appended = await appendNote(store, noteAppend("src/a.ts", "a"));

    const checkoutEntries = readdirSync(repositoryDir, { recursive: true }).map(String).filter((entry) => !entry.startsWith(".git/") && entry !== ".git");
    expect(checkoutEntries.sort()).toEqual([".repo-map", ".repo-map/.gitignore", ".repo-map/notes", ".repo-map/notes/src", ".repo-map/notes/src/a.ts.jsonl"]);
    expect(await noteVersions(store, "src/a.ts")).toEqual([appended]);
  });

  test("an append into a store outside the repository creates the memory-store store", async () => {
    const store = temporaryStore();
    await appendNote(store, noteAppend("src/a.ts", "a"));

    expect(readdirSync(store.directory)).toContain(".memory_store");
    expect(existsSync(join(store.directory, "notes", "src", "a.ts.jsonl"))).toBe(true);
  });
});
