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
  return { store: STORE, root, directory: join(root, STORE) };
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
    ["a git conflict marker line", "<<<<<<< HEAD\n"],
    ["a line that is no JSON", "not json\n"],
  ] as const)("a note log holding %s fails the read with store_malformed", async (_damage, brokenLine) => {
    const store = temporaryStore();
    await appendNote(store, noteAppend("src/a.ts", "a"));
    const log = join(store.directory, "notes", "src", "a.ts.jsonl");
    writeStoreFile(log, readFileSync(log, "utf8") + brokenLine);

    for (const read of [() => noteVersions(store, "src/a.ts"), () => latestNotes(store, ["src/a.ts"])]) {
      const error = await read().catch((caught: unknown) => caught);
      expect(error).toBeInstanceOf(RepoMapError);
      expect((error as RepoMapError).code).toBe("store_malformed");
    }
  });
});

function noteLogFile(store: ResolvedStore, path: string): string {
  return join(store.directory, "notes", `${path}.jsonl`);
}

function storedLines(store: ResolvedStore, path: string): { id: string; data: Record<string, unknown> }[] {
  const logText = readFileSync(noteLogFile(store, path), "utf8");
  return logText.trim().split("\n").map((logLine) => JSON.parse(logLine));
}

/** A log line as memory-store writes it; `content` null is a confirmation. */
function rawNoteLine(seq: number, content: NoteContent | null, authorId: string): string {
  const text = content ?? { summary: null, description: null, consumes: null, provides: null, invariants: null, state: null, facts: null };
  const data = { ...text, author_role: "coder", author_id: authorId, baseline: JSON.stringify({ content: `hash-${seq}`, imports: {} }) };
  const at = new Date(Date.UTC(2024, 0, seq)).toISOString();
  return `${JSON.stringify({ seq, at, by: `coder:${authorId}`, op: "add", id: `note-${seq}`, data })}\n`;
}

describe("confirmations without text", () => {
  test("an append of the text in force stores no text; every version reads with the text in force at it", async () => {
    const store = temporaryStore();
    const written = await appendNote(store, noteAppend("src/a.ts", "first", "a1"));
    const confirmed = await appendNote(store, { ...noteAppend("src/a.ts", "first", "a2"), baseline: { content: "newer", imports: {} } });
    const rewritten = await appendNote(store, noteAppend("src/a.ts", "second", "a3"));
    const reconfirmed = await appendNote(store, noteAppend("src/a.ts", "second", "a4"));

    expect(storedLines(store, "src/a.ts").map((stored) => stored.data.summary)).toEqual(["first", null, "second", null]);
    expect(storedLines(store, "src/a.ts")[1]!.data).toMatchObject({ description: null, consumes: null, facts: null });

    expect(confirmed.note).toMatchObject({ ...noteContent("first"), author: { role: "coder", id: "a2" } });
    expect(confirmed.baseline).toEqual({ content: "newer", imports: {} });
    expect(reconfirmed.note).toMatchObject({ ...noteContent("second"), author: { role: "coder", id: "a4" } });
    expect(new Set([written, confirmed, rewritten, reconfirmed].map((stored) => stored.note.version)).size).toBe(4);

    const versions = await noteVersions(store, "src/a.ts");
    expect(versions).toEqual([written, confirmed, rewritten, reconfirmed]);
    expect((await latestNotes(store, ["src/a.ts"])).get("src/a.ts")).toEqual(reconfirmed);
  });

  test("a log in the earlier format, whose confirmations carry text, reads by the same rule", async () => {
    const store = temporaryStore();
    const log = noteLogFile(store, "src/a.ts");
    writeStoreFile(log, rawNoteLine(1, noteContent("first"), "a1") + rawNoteLine(2, noteContent("first"), "a2") + rawNoteLine(3, null, "a3"));

    const versions = await noteVersions(store, "src/a.ts");
    expect(versions.map((stored) => [stored.note.summary, stored.note.author.id, stored.note.version, stored.baseline.content])).toEqual([
      ["first", "a1", "note-1", "hash-1"],
      ["first", "a2", "note-2", "hash-2"],
      ["first", "a3", "note-3", "hash-3"],
    ]);
    expect(versions[2]!.note).toMatchObject(noteContent("first"));
  });

  test("a log whose first version has no text rejects with store_malformed naming the file and stays unchanged", async () => {
    const store = temporaryStore();
    const log = noteLogFile(store, "src/a.ts");
    writeStoreFile(log, rawNoteLine(1, null, "a1") + rawNoteLine(2, noteContent("first"), "a2"));
    const before = readFileSync(log);

    for (const read of [() => noteVersions(store, "src/a.ts"), () => latestNotes(store, ["src/a.ts"]), () => appendNote(store, noteAppend("src/a.ts", "x"))]) {
      const error = await read().catch((caught: unknown) => caught);
      expect(error).toBeInstanceOf(RepoMapError);
      expect((error as RepoMapError).code).toBe("store_malformed");
      expect((error as RepoMapError).message).toContain(log);
    }
    expect(readFileSync(log)).toEqual(before);
  });
});

/** Every path of the checkout outside `.git/`, sorted. */
function checkoutEntries(repositoryDir: string): string[] {
  const entries = readdirSync(repositoryDir, { recursive: true }).map(String);
  return entries.filter((entry) => !entry.startsWith(".git/") && entry !== ".git").sort();
}

describe("the store an append creates", () => {
  test("an append for a checkout holding a left-over .repo-map/ goes to the store under the root and writes nothing into the checkout", async () => {
    const repositoryDir = createRepository();
    writeRepositoryFile(repositoryDir, ".repo-map/.gitignore", "*\n!*.jsonl\n");
    const checkoutBefore = checkoutEntries(repositoryDir);
    const store = await resolveStore(repositoryDir, { root: createTemporaryDirectory() });

    const appended = await appendNote(store, noteAppend("src/a.ts", "a"));

    expect(readdirSync(store.directory)).toContain(".memory_store");
    expect(existsSync(noteLogFile(store, "src/a.ts"))).toBe(true);
    expect(checkoutEntries(repositoryDir)).toEqual(checkoutBefore);
    expect(readFileSync(join(repositoryDir, ".repo-map", ".gitignore"), "utf8")).toBe("*\n!*.jsonl\n");
    expect(await noteVersions(store, "src/a.ts")).toEqual([appended]);
  });

  test("an append into a store outside the repository creates the memory-store store", async () => {
    const store = temporaryStore();
    await appendNote(store, noteAppend("src/a.ts", "a"));

    expect(readdirSync(store.directory)).toContain(".memory_store");
    expect(existsSync(join(store.directory, "notes", "src", "a.ts.jsonl"))).toBe(true);
  });
});
