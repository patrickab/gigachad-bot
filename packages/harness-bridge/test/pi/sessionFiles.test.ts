// The cache of parsed session files: what it reads again after an append or rewrite, and what it releases.
import { afterEach, beforeEach, expect, jest, test } from "bun:test";
import { appendFile, mkdtemp, readFile, rename, rm, stat, truncate, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { SessionFileCache, UNUSED_FILE_RELEASE_MS } from "../../src/pi/service/sessionFiles";
import { activeBranch, parseSessionFile, parseSessionFileInSlices } from "../../src/pi/sessionFile";
import { PiSessionWriter, textPart } from "../support/piSessionWriter";

const HEADER = new PiSessionWriter({ id: "session" }).content();
const FIRST = entryLine("a", null);
const SECOND = entryLine("b", "a");

let directory: string;
let file: string;
let cache: SessionFileCache;

beforeEach(async () => {
  directory = await mkdtemp(join(tmpdir(), "pi-session-files-"));
  file = join(directory, "session.jsonl");
  cache = new SessionFileCache();
  await writeFile(file, HEADER + FIRST + SECOND);
});
afterEach(async () => {
  jest.useRealTimers();
  await rm(directory, { recursive: true, force: true });
});

function entryLine(id: string, parentId: string | null, text = `täxt of ${id}`): string {
  const writer = PiSessionWriter.continuing("");
  writer.branchFrom(parentId);
  writer.user([textPart(text)], { id });
  return writer.content();
}

async function readIds(): Promise<string[]> {
  const { header, entries } = await cache.read(file);
  const fresh = parseSessionFile(await readFile(file));
  expect({ header, entries }).toEqual(fresh);
  return entries.map((entry) => entry.id);
}

test("repeated reads of an unchanged file read it once", async () => {
  const { size } = await stat(file);
  for (let read = 0; read < 5; read++) expect(await readIds()).toEqual(["a", "b"]);
  expect(cache.reads).toEqual({ wholeFiles: 1, bytes: size });
});

test("concurrent reads share one read", async () => {
  const answers = await Promise.all(Array.from({ length: 10 }, () => cache.read(file)));
  expect(new Set(answers).size).toBe(1);
  expect(cache.reads.wholeFiles).toBe(1);
});

test("concurrent reads share one read of a file larger than the bound", async () => {
  cache = new SessionFileCache(1);
  await Promise.all([cache.read(file), cache.read(file), cache.read(file)]);
  expect(cache.reads.wholeFiles).toBe(1);
  await cache.read(file);
  expect(cache.reads.wholeFiles).toBe(2);
});

test("a read that joins a running one still sees what was written before it", async () => {
  const running = cache.read(file);
  await appendFile(file, entryLine("c", "b"));
  const [, joined] = await Promise.all([running, cache.read(file)]);
  expect(joined.entries.at(-1)!.id).toBe("c");
});

test("an append is read from the parsed part's end on, and leaves the earlier answer as it was", async () => {
  await appendFile(file, entryLine("long", "b", "x".repeat(100_000)));
  const earlier = await cache.read(file);
  const bytesBefore = cache.reads.bytes;

  await appendFile(file, entryLine("c", "long"));
  expect(await readIds()).toEqual(["a", "b", "long", "c"]);
  expect(cache.reads.wholeFiles).toBe(1);
  expect(cache.reads.bytes - bytesBefore).toBeLessThan(5_000);
  expect(earlier.entries).toHaveLength(3);
});

test("a rewind's append moves the active branch without a whole read", async () => {
  await cache.read(file);
  await appendFile(file, entryLine("c", "a"));
  const { entries } = await cache.read(file);
  expect(activeBranch(entries).map((entry) => entry.id)).toEqual(["a", "c"]);
  expect(cache.reads.wholeFiles).toBe(1);
});

test("a half-written last line is skipped until it is complete, cut anywhere", async () => {
  const added = Buffer.from(entryLine("c", "b"));
  const insideUmlaut = added.indexOf(Buffer.from("ä")) + 1;
  for (const cut of [1, insideUmlaut]) {
    await writeFile(file, HEADER + FIRST + SECOND);
    await appendFile(file, added.subarray(0, cut));
    expect(await readIds()).toEqual(["a", "b"]);
    await appendFile(file, added.subarray(cut));
    expect(await readIds()).toEqual(["a", "b", "c"]);
  }
});

test("a whole last line without its newline is answered once, also after the newline came", async () => {
  await cache.read(file);
  await appendFile(file, entryLine("c", "b").trimEnd());
  expect(await readIds()).toEqual(["a", "b", "c"]);
  await appendFile(file, `\n${entryLine("d", "c")}`);
  expect(await readIds()).toEqual(["a", "b", "c", "d"]);
  expect(cache.reads.wholeFiles).toBe(1);
});

const REWRITES: [string, () => Promise<void>, string[]][] = [
  ["truncated", () => truncate(file, Buffer.byteLength(HEADER + FIRST)), ["a"]],
  ["rewritten in place, larger", () => writeFile(file, HEADER + entryLine("x", null) + SECOND + entryLine("y", "b")), ["x", "b", "y"]],
  ["replaced by a larger file", () => replaceFile(HEADER + entryLine("x", null) + SECOND + entryLine("y", "b")), ["x", "b", "y"]],
  ["replaced by one of the same size", () => replaceFile(HEADER + entryLine("x", null) + SECOND), ["x", "b"]],
];

async function replaceFile(content: string): Promise<void> {
  await writeFile(`${file}.new`, content);
  await rename(`${file}.new`, file);
}

test.each(REWRITES)("a file %s is read whole", async (_, rewrite, expectedIds) => {
  await cache.read(file);
  await rewrite();
  expect(await readIds()).toEqual(expectedIds);
  expect(cache.reads.wholeFiles).toBe(2);
});

test("a deleted file rejects ENOENT and is read anew once it is back", async () => {
  await cache.read(file);
  await rm(file);
  await expect(cache.read(file)).rejects.toMatchObject({ code: "ENOENT" });
  await writeFile(file, HEADER + FIRST);
  expect(await readIds()).toEqual(["a"]);
});

test("a file without a session header rejects and is no answer later", async () => {
  await writeFile(file, FIRST);
  await expect(cache.read(file)).rejects.toMatchObject({ code: "invalid_input" });
  await writeFile(file, HEADER + FIRST);
  expect(await readIds()).toEqual(["a"]);
});

test("a long file is parsed in slices, between which the event loop runs, to what one piece gives", async () => {
  const longText = "täxt 🙂 ".repeat(20_000);
  const lines = Array.from({ length: 40 }, (_, index) => entryLine(`long ${index}`, null, longText));
  const wholeLines = HEADER + lines.join("") + "{broken\n" + SECOND;
  await writeFile(file, wholeLines + entryLine("last", "b").trimEnd());
  const content = await readFile(file);

  let loopTurns = 0;
  let isParsing = true;
  const countLoopTurn = () => {
    if (!isParsing) return;
    loopTurns++;
    setImmediate(countLoopTurn);
  };
  setImmediate(countLoopTurn);
  const sliced = await parseSessionFileInSlices(content, (value) => value);
  isParsing = false;

  expect(loopTurns).toBeGreaterThan(3);
  expect(sliced).toEqual(parseSessionFile(content));
  expect(await readIds()).toHaveLength(42);
  expect((await cache.read(file)).wholeLineBytes).toBe(Buffer.byteLength(wholeLines));
});

test("a caller cannot change what later reads answer", async () => {
  const { entries } = await cache.read(file);
  const entry = entries[0] as unknown as { message: { content: { text: string }[] } };
  expect(() => (entries as unknown[]).pop()).toThrow();
  expect(() => (entry.message.content[0]!.text = "changed")).toThrow();
  expect(await readIds()).toEqual(["a", "b"]);
});

test("a file unused for the idle time is released and read whole at its next read, one in use stays", async () => {
  jest.useFakeTimers();
  await cache.read(file);
  for (let read = 0; read < 3; read++) {
    jest.advanceTimersByTime(UNUSED_FILE_RELEASE_MS - 1);
    await cache.read(file);
  }
  expect(cache.reads.wholeFiles).toBe(1);

  jest.advanceTimersByTime(UNUSED_FILE_RELEASE_MS);
  expect(await readIds()).toEqual(["a", "b"]);
  expect(cache.reads.wholeFiles).toBe(2);
});

test("beyond the bound the least recently used file is dropped", async () => {
  const { size } = await stat(file);
  const [second, third] = [join(directory, "second.jsonl"), join(directory, "third.jsonl")];
  await Promise.all([second, third].map((path) => writeFile(path, HEADER + FIRST + SECOND)));
  cache = new SessionFileCache(2 * size);
  for (const path of [file, second, file, third]) await cache.read(path);

  const wholeReadsOf = async (path: string) => {
    const readsBefore = cache.reads.wholeFiles;
    await cache.read(path);
    return cache.reads.wholeFiles - readsBefore;
  };
  expect([await wholeReadsOf(file), await wholeReadsOf(third), await wholeReadsOf(second)]).toEqual([0, 0, 1]);
});
