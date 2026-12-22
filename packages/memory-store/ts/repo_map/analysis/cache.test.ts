/**
 * Tests of the parse cache (./cache.ts) through `analyseFiles`: hits, damaged and foreign caches, kills part-way on
 * one thread and on parse workers, and the bound. A kill is a child process that SIGKILLs itself as it is about to
 * write a given cache entry, found by counting the JSON texts of extractions it writes.
 */
import { afterEach, expect, test } from "bun:test";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, renameSync, rmSync, utimesSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join } from "node:path";
import { CACHE_DIRECTORY, cacheEntryPath, MAX_CACHE_ENTRIES, MAX_ENTRIES_PER_SHARD, openExtractionCache } from "./cache.ts";
import { extract } from "./extract.ts";
import { analyseFiles } from "./index.ts";
import { MIN_FILES_FOR_WORKERS } from "./pool.ts";
import { unitFor } from "./languages/index.ts";
import type { AnalysisInput, FileAnalysis } from "./types.ts";

const PATH = "src/a.ts";
const CONTENT = "export function run(): void {}\n";
const UNIT = unitFor(PATH)!;
const FORMER_BOUND = 5_000;

const temporaryDirectories: string[] = [];

afterEach(() => {
  for (const directory of temporaryDirectories.splice(0)) rmSync(directory, { recursive: true, force: true });
});

function temporaryStore(): string {
  const directory = mkdtempSync(join(tmpdir(), "repo-map-cache-"));
  temporaryDirectories.push(directory);
  return directory;
}

async function analyseAll(storeDirectory: string | null, inputs: readonly AnalysisInput[]): Promise<Map<string, FileAnalysis>> {
  const context = { files: new Set(inputs.map((input) => input.path)), configs: new Map<string, string>(), storeDirectory };
  return analyseFiles(inputs, context);
}

async function analyse(storeDirectory: string | null, content = CONTENT): Promise<FileAnalysis> {
  return (await analyseAll(storeDirectory, [{ path: PATH, content }])).get(PATH)!;
}

function entryPath(store: string, content = CONTENT): string {
  return cacheEntryPath(store, content, UNIT);
}

/** Rename the definition `run` in the cached entry, so a hit shows in the result. */
function markEntry(store: string, content = CONTENT): void {
  const file = entryPath(store, content);
  writeFileSync(file, readFileSync(file, "utf8").replaceAll('"name":"run"', '"name":"fromCache"'));
}

function definitionNames(analysis: FileAnalysis): string[] {
  return analysis.definitions.map((definition) => definition.name);
}

function numberedInputs(count: number, prefix: string): AnalysisInput[] {
  return Array.from({ length: count }, (_, index) => ({ path: `src/${prefix}${index}.ts`, content: `// ${prefix} ${index}\n${CONTENT}` }));
}

test("an entry put is answered at once by a fresh cache of the same store", async () => {
  const store = temporaryStore();
  const extraction = await extract(CONTENT, UNIT);
  const writingCache = openExtractionCache(store);
  writingCache.put(writingCache.get(CONTENT, UNIT).key, extraction);
  expect(openExtractionCache(store).get(CONTENT, UNIT).extraction).toEqual(extraction);
});

test("a second call answers from the cache", async () => {
  const store = temporaryStore();
  expect(definitionNames(await analyse(store))).toEqual(["run"]);
  markEntry(store);
  expect(definitionNames(await analyse(store))).toEqual(["fromCache"]);
});

test.each<[string, (store: string) => void]>([
  ["a deleted cache", (store) => rmSync(join(store, CACHE_DIRECTORY), { recursive: true })],
  ["an entry that is not JSON", (store) => writeFileSync(entryPath(store), "{ half")],
  ["a damaged entry", (store) => writeFileSync(entryPath(store), JSON.stringify({ outcome: "ok" }))],
  ["an entry of another key", (store) => renameSync(entryPath(store), join(dirname(entryPath(store)), "another key.json"))],
  [
    "a cache of the former single-file layout",
    (store) => {
      const extraction = readFileSync(entryPath(store), "utf8").replaceAll('"name":"run"', '"name":"fromCache"');
      rmSync(entryPath(store));
      const formerFile = { format: 1, entries: [[basename(entryPath(store), ".json"), JSON.parse(extraction)]] };
      writeFileSync(join(store, CACHE_DIRECTORY, "extractions.json"), JSON.stringify(formerFile));
    },
  ],
])("%s gives the uncached result", async (_case, damage) => {
  const uncached = await analyse(null);
  const store = temporaryStore();
  await analyse(store);
  damage(store);
  expect(await analyse(store)).toEqual(uncached);
});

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

/**
 * Run `analyseFiles` on `inputs` in a child process that kills itself with SIGKILL as it is about to write its
 * `writeCount`-th cache entry, so exactly `writeCount - 1` entries are written before the kill.
 */
function analyseUntilKilled(store: string, inputs: readonly AnalysisInput[], writeCount: number, workersSetting: string): void {
  const killedBeforeWrite = `
    import { analyseFiles } from ${JSON.stringify(join(import.meta.dir, "index.ts"))};
    const stringify = JSON.stringify;
    let extractionWriteCount = 0;
    JSON.stringify = (value, ...rest) => {
      const isExtraction = typeof value === "object" && value !== null && "outcome" in value;
      if (isExtraction && ++extractionWriteCount === ${writeCount}) process.kill(process.pid, "SIGKILL");
      return stringify(value, ...rest);
    };
    await analyseFiles(${JSON.stringify(inputs)}, { files: new Set(), configs: new Map(), storeDirectory: ${JSON.stringify(store)} });
  `;
  const child = Bun.spawnSync(["bun", "-e", killedBeforeWrite], { env: { ...process.env, REPO_MAP_PARSE_WORKERS: workersSetting } });
  expect(child.signalCode).toBe("SIGKILL");
}

test("an analysis killed part-way keeps what it parsed, and the next one parses only the rest", async () => {
  const store = temporaryStore();
  const inputs = numberedInputs(3, "killed");
  analyseUntilKilled(store, inputs, 3, "0");

  markEntry(store, inputs[0]!.content);
  markEntry(store, inputs[1]!.content);
  expect(existsSync(entryPath(store, inputs[2]!.content))).toBe(false);

  const analyses = await analyseAll(store, inputs);
  expect(inputs.map((input) => definitionNames(analyses.get(input.path)!))).toEqual([["fromCache"], ["fromCache"], ["run"]]);
  expect(existsSync(entryPath(store, inputs[2]!.content))).toBe(true);
});

test("a parallel analysis killed part-way keeps the extractions whose results were back, and the next one extracts only the rest", async () => {
  const store = temporaryStore();
  const inputs = numberedInputs(MIN_FILES_FOR_WORKERS + 4, "parallel");
  const writtenBeforeKill = 20;
  analyseUntilKilled(store, inputs, writtenBeforeKill + 1, "2");

  const keptInputs = inputs.filter((input) => existsSync(entryPath(store, input.content)));
  expect(keptInputs.length).toBe(writtenBeforeKill);
  for (const input of keptInputs) markEntry(store, input.content);

  const previousSetting = process.env.REPO_MAP_PARSE_WORKERS;
  process.env.REPO_MAP_PARSE_WORKERS = "2";
  try {
    const analyses = await analyseAll(store, inputs);
    const isKept = (input: AnalysisInput) => keptInputs.includes(input);
    const expectedNames = inputs.map((input) => (isKept(input) ? ["fromCache"] : ["run"]));
    expect(inputs.map((input) => definitionNames(analyses.get(input.path)!))).toEqual(expectedNames);
  } finally {
    if (previousSetting === undefined) delete process.env.REPO_MAP_PARSE_WORKERS;
    else process.env.REPO_MAP_PARSE_WORKERS = previousSetting;
  }
  expect(inputs.every((input) => existsSync(entryPath(store, input.content)))).toBe(true);
});

/** `count` inputs whose cache entries all lie in one shard. */
function inputsOfOneShard(store: string, count: number): AnalysisInput[] {
  const inputsByShard = new Map<string, AnalysisInput[]>();
  for (let index = 0; ; index += 1) {
    const input = { path: `src/shard${index}.ts`, content: `// shard ${index}\n${CONTENT}` };
    const shard = dirname(entryPath(store, input.content));
    const shardInputs = [...(inputsByShard.get(shard) ?? []), input];
    if (shardInputs.length === count) return shardInputs;
    inputsByShard.set(shard, shardInputs);
  }
}

test("a read never drops its own entries when their shard is over its bound", async () => {
  const store = temporaryStore();
  const inputs = inputsOfOneShard(store, MAX_ENTRIES_PER_SHARD + 8);
  const cachedBefore = inputs.slice(0, 8);
  await analyseAll(store, cachedBefore);
  const shard = dirname(entryPath(store, inputs[0]!.content));
  const markedExtraction = readFileSync(entryPath(store, inputs[0]!.content), "utf8");
  const unusedFiles = Array.from({ length: MAX_ENTRIES_PER_SHARD }, (_, index) => join(shard, `unused ${index}.json`));
  for (const file of unusedFiles) {
    writeFileSync(file, markedExtraction);
    utimesSync(file, new Date(Date.UTC(2020, 0, 1)), new Date(Date.UTC(2020, 0, 1)));
  }

  await analyseAll(store, inputs);

  expect(inputs.filter((input) => !existsSync(entryPath(store, input.content)))).toEqual([]);
  expect(unusedFiles.filter((file) => existsSync(file))).toEqual([]);
  for (const input of inputs) markEntry(store, input.content);
  const analyses = await analyseAll(store, inputs);
  expect(inputs.every((input) => definitionNames(analyses.get(input.path)!)[0] === "fromCache")).toBe(true);
});

test("a read that fills one shard beyond its bound keeps every entry it used", async () => {
  const store = temporaryStore();
  const inputs = inputsOfOneShard(store, MAX_ENTRIES_PER_SHARD + 8);
  await analyseAll(store, inputs.slice(0, 1));
  const unusedFile = join(dirname(entryPath(store, inputs[0]!.content)), "unused.json");
  writeFileSync(unusedFile, readFileSync(entryPath(store, inputs[0]!.content), "utf8"));
  utimesSync(unusedFile, new Date(Date.UTC(2020, 0, 1)), new Date(Date.UTC(2020, 0, 1)));
  rmSync(entryPath(store, inputs[0]!.content));

  await analyseAll(store, inputs);

  expect(inputs.filter((input) => !existsSync(entryPath(store, input.content)))).toEqual([]);
});

test("reads keep each other's entries beyond the former bound, and a full shard drops the least recently used", async () => {
  const store = temporaryStore();
  await analyse(store);
  const markedExtraction = readFileSync(entryPath(store), "utf8").replaceAll('"name":"run"', '"name":"fromCache"');
  const largeRead = numberedInputs(FORMER_BOUND + 1, "large");
  for (const input of largeRead) {
    mkdirSync(dirname(entryPath(store, input.content)), { recursive: true });
    writeFileSync(entryPath(store, input.content), markedExtraction);
  }
  const isWhollyFromCache = (analyses: Map<string, FileAnalysis>) =>
    [...analyses.values()].every((analysis) => definitionNames(analysis)[0] === "fromCache");

  expect(isWhollyFromCache(await analyseAll(store, largeRead))).toBe(true);
  await analyseAll(store, numberedInputs(3, "few"));
  expect(isWhollyFromCache(await analyseAll(store, largeRead))).toBe(true);

  const newContent = "export const fresh = 1;\n";
  const shard = dirname(entryPath(store, newContent));
  const filesAlreadyInShard = readdirSync(shard).map((name) => join(shard, name));
  const unusedFiles = Array.from({ length: MAX_ENTRIES_PER_SHARD }, (_, index) => join(shard, `unused ${index}.json`));
  unusedFiles.forEach((file, index) => {
    writeFileSync(file, markedExtraction);
    const usedAt = new Date(Date.UTC(2020, 0, 1) + index * 1_000);
    utimesSync(file, usedAt, usedAt);
  });

  await analyse(store, newContent);

  const excessCount = filesAlreadyInShard.length + 1;
  expect(readdirSync(shard).length).toBe(MAX_ENTRIES_PER_SHARD);
  expect(unusedFiles.filter((file) => !existsSync(file))).toEqual(unusedFiles.slice(0, excessCount));
  expect([...filesAlreadyInShard, entryPath(store, newContent)].every((file) => existsSync(file))).toBe(true);
  const entriesDirectory = dirname(shard);
  const entryCount = readdirSync(entriesDirectory).reduce((count, name) => count + readdirSync(join(entriesDirectory, name)).length, 0);
  expect(entryCount).toBeLessThanOrEqual(MAX_CACHE_ENTRIES);
});
