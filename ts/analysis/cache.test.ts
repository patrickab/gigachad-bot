import { afterEach, expect, test } from "bun:test";
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { cacheFilePath, CACHE_DIRECTORY, MAX_CACHE_ENTRIES } from "./cache.ts";
import { analyseFiles } from "./index.ts";
import type { FileAnalysis } from "./types.ts";

const PATH = "src/a.ts";
const CONTENT = "export function run(): void {}\n";

const temporaryDirectories: string[] = [];

afterEach(() => {
  for (const directory of temporaryDirectories.splice(0)) rmSync(directory, { recursive: true, force: true });
});

function temporaryStore(): string {
  const directory = mkdtempSync(join(tmpdir(), "repo-map-cache-"));
  temporaryDirectories.push(directory);
  return directory;
}

async function analyse(storeDirectory: string | null, content = CONTENT, path = PATH): Promise<FileAnalysis> {
  const context = { files: new Set([PATH]), configs: new Map<string, string>(), storeDirectory };
  return (await analyseFiles([{ path, content }], context)).get(path)!;
}

function readCacheFile(storeDirectory: string): { format: number; entries: [string, unknown][] } {
  return JSON.parse(readFileSync(cacheFilePath(storeDirectory), "utf8"));
}

function definitionNames(analysis: FileAnalysis): string[] {
  return analysis.definitions.map((definition) => definition.name);
}

test("a second call answers from the cache", async () => {
  const store = temporaryStore();
  expect(definitionNames(await analyse(store))).toEqual(["run"]);

  const edited = readFileSync(cacheFilePath(store), "utf8").replaceAll('"name":"run"', '"name":"fromCache"');
  writeFileSync(cacheFilePath(store), edited);

  expect(definitionNames(await analyse(store))).toEqual(["fromCache"]);
});

test.each<[string, (store: string) => void]>([
  ["a deleted cache", (store) => rmSync(join(store, CACHE_DIRECTORY), { recursive: true })],
  ["a cache file that is not JSON", (store) => writeFileSync(cacheFilePath(store), "{ half")],
  ["a damaged entry", (store) => rewriteEntries(store, (entries) => entries.map(([key]) => [key, { outcome: "ok" }]))],
  ["an entry of another key", (store) => rewriteEntries(store, (entries) => entries.map(([, extraction]) => ["another key", extraction]))],
  ["a cache file of another format", (store) => writeFileSync(cacheFilePath(store), JSON.stringify({ ...readCacheFile(store), format: 0 }))],
])("%s gives the uncached result", async (_case, damage) => {
  const uncached = await analyse(null);
  const store = temporaryStore();
  await analyse(store);
  damage(store);
  expect(await analyse(store)).toEqual(uncached);
});

function rewriteEntries(store: string, rewrite: (entries: [string, unknown][]) => [string, unknown][]): void {
  const cacheFile = readCacheFile(store);
  writeFileSync(cacheFilePath(store), JSON.stringify({ ...cacheFile, entries: rewrite(cacheFile.entries) }));
}

test("a null store directory writes nothing, not even relative to the working directory", async () => {
  const workingDirectory = temporaryStore();
  const previousWorkingDirectory = process.cwd();
  process.chdir(workingDirectory);
  try {
    await analyse(null);
  } finally {
    process.chdir(previousWorkingDirectory);
  }
  expect(readdirSync(workingDirectory)).toEqual([]);
});

test("a store directory that cannot be written fails nothing", async () => {
  const storeThatIsAFile = join(temporaryStore(), "store");
  writeFileSync(storeThatIsAFile, "");
  expect(await analyse(storeThatIsAFile)).toEqual(await analyse(null));
  expect(existsSync(`${storeThatIsAFile}/${CACHE_DIRECTORY}`)).toBe(false);
});

test("the cache stays within its bound and drops the entries saved longest ago first", async () => {
  const store = temporaryStore();
  await analyse(store);
  const [currentEntry] = readCacheFile(store).entries;
  const olderEntries = Array.from({ length: MAX_CACHE_ENTRIES }, (_, index) => [`older ${index}`, currentEntry![1]]);
  writeFileSync(cacheFilePath(store), JSON.stringify({ ...readCacheFile(store), entries: [...olderEntries, currentEntry] }));

  await analyse(store, "export const changed = 1;\n");

  const keys = readCacheFile(store).entries.map(([key]) => key);
  expect(keys.length).toBe(MAX_CACHE_ENTRIES);
  expect(keys).not.toContain("older 0");
  expect(keys).not.toContain("older 1");
  expect(keys).toContain("older 2");
  expect(keys.slice(-2)).toContain(currentEntry![0]);
});
