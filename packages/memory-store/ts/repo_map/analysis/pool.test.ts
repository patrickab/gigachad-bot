/**
 * Tests of the parse worker pool (./pool.ts) through `analyseFiles` and `extractAll`: same answers as the calling
 * thread, the small-call rule, failures in workers, the setting and the workers' lifetime. Faults come from the
 * fixture worker entry ./fixtures/faulty-worker.ts; a spy on the host's `Worker` counts the workers started.
 *
 * Every worker is a real thread. The parity test and the one of files failing in a worker also parse in them; the others
 * send files the fixture answers unparsed, since a worker spends over a second of CPU on compiling grammars.
 */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { RepoMapError } from "../types.ts";
import { cacheEntryPath, openExtractionCache } from "./cache.ts";
import { analyseFiles } from "./index.ts";
import { unitFor } from "./languages/index.ts";
import { extractAll, MIN_FILES_FOR_WORKERS, workerCountFor, workerLimitOf, WORKERS_SETTING, type ExtractionRequest } from "./pool.ts";
import type { Extraction } from "./extract.ts";
import type { AnalysisInput, FileAnalysis } from "./types.ts";

const FAULTY_WORKER_ENTRY = new URL("./fixtures/faulty-worker.ts", import.meta.url);
const MISSING_WORKER_ENTRY = new URL("./fixtures/no-such-worker.ts", import.meta.url);
const ENOUGH_FILES_FOR_TWO_WORKERS = MIN_FILES_FOR_WORKERS + 4;
const SUBPROCESS_TIMEOUT_MS = 30_000;

const HostWorker = globalThis.Worker;
const previousSetting = process.env[WORKERS_SETTING];
const temporaryDirectories: string[] = [];
let startedWorkerCount = 0;

beforeEach(() => {
  startedWorkerCount = 0;
  globalThis.Worker = class CountedWorker extends HostWorker {
    constructor(...parameters: ConstructorParameters<typeof Worker>) {
      super(...parameters);
      startedWorkerCount += 1;
    }
  };
  process.env[WORKERS_SETTING] = "2";
});

afterEach(() => {
  globalThis.Worker = HostWorker;
  if (previousSetting === undefined) delete process.env[WORKERS_SETTING];
  else process.env[WORKERS_SETTING] = previousSetting;
  for (const directory of temporaryDirectories.splice(0)) rmSync(directory, { recursive: true, force: true });
});

function temporaryStore(): string {
  const directory = mkdtempSync(join(tmpdir(), "repo-map-pool-"));
  temporaryDirectories.push(directory);
  return directory;
}

/** `count` files of TypeScript, TSX, JavaScript and Python in turn, each importing the one before it of its language. */
function mixedInputs(count: number): AnalysisInput[] {
  const languageFiles = [
    (index: number) => ({ path: `src/m${index}.ts`, content: `import { m${index - 4} } from "./m${index - 4}";\nexport const m${index}: number = ${index};\n` }),
    (index: number) => ({ path: `src/v${index}.tsx`, content: `import { m${index - 1} } from "./m${index - 1}";\nexport function V${index}() { return <div>{m${index - 1}}</div>; }\n` }),
    (index: number) => ({ path: `lib/j${index}.js`, content: `const { j${index - 4} } = require("./j${index - 4}");\nexport function j${index}() { return ${index}; }\n` }),
    (index: number) => ({ path: `py/p${index}.py`, content: `from py.p${index - 4} import p${index - 4}\n\ndef p${index}():\n    return ${index}\n` }),
  ];
  return Array.from({ length: count }, (_, index) => languageFiles[index % languageFiles.length]!(index));
}

/** `count` files of TypeScript alone: enough where a case is about the workers, as each worker compiles every grammar it meets. */
function typeScriptInputs(count: number): AnalysisInput[] {
  return Array.from({ length: count }, (_, index) => ({ path: `src/m${index}.ts`, content: `export const m${index}: number = ${index};\n` }));
}

/** `count` files the fixture worker answers without a parse. */
function unparsedInputs(count: number): AnalysisInput[] {
  return typeScriptInputs(count).map((input) => ({ ...input, path: `unparsed/${input.path}` }));
}

function contextOf(inputs: readonly AnalysisInput[], storeDirectory: string | null) {
  return { files: new Set(inputs.map((input) => input.path)), configs: new Map<string, string>(), storeDirectory };
}

async function analyseWith(workersSetting: string, inputs: readonly AnalysisInput[], storeDirectory: string | null = null): Promise<Map<string, FileAnalysis>> {
  process.env[WORKERS_SETTING] = workersSetting;
  return analyseFiles(inputs, contextOf(inputs, storeDirectory));
}

function requestsOf(inputs: readonly AnalysisInput[]): ExtractionRequest[] {
  return inputs.map((input) => ({ ...input, unit: unitFor(input.path)! }));
}

async function extractOnCallingThread(inputs: readonly AnalysisInput[]): Promise<Map<string, Extraction>> {
  const setting = process.env[WORKERS_SETTING];
  process.env[WORKERS_SETTING] = "0";
  try {
    return await extractAll(requestsOf(inputs), openExtractionCache(null));
  } finally {
    process.env[WORKERS_SETTING] = setting;
  }
}

/** `ordinaryInputs` with the fault files placed among them, so a worker holds others while a fault strikes. */
function inputsWithFaults(ordinaryInputs: AnalysisInput[], ...faultPaths: string[]): AnalysisInput[] {
  const inputs = [...ordinaryInputs];
  faultPaths.forEach((path, index) => inputs.splice(10 + index * 7, 0, { path, content: `export const fault${index} = ${index};\n` }));
  return inputs;
}

test("a parallel read answers what the calling thread answers, in input order", async () => {
  const inputs = mixedInputs(ENOUGH_FILES_FOR_TWO_WORKERS);
  const onCallingThread = await analyseWith("0", inputs);
  expect(startedWorkerCount).toBe(0);
  const onWorkers = await analyseWith("2", inputs);
  expect(startedWorkerCount).toBe(2);
  expect([...onWorkers]).toEqual([...onCallingThread]);
  expect([...onWorkers.keys()]).toEqual(inputs.map((input) => input.path));
});

test("a call below the small-call rule and a call answered wholly from the cache start no worker", async () => {
  await analyseWith("2", typeScriptInputs(MIN_FILES_FOR_WORKERS - 1));
  expect(startedWorkerCount).toBe(0);

  const store = temporaryStore();
  const requests = requestsOf(unparsedInputs(ENOUGH_FILES_FOR_TWO_WORKERS));
  await extractAll(requests, openExtractionCache(store), FAULTY_WORKER_ENTRY);
  expect(startedWorkerCount).toBe(2);
  await extractAll(requests, openExtractionCache(store), FAULTY_WORKER_ENTRY);
  expect(startedWorkerCount).toBe(2);
});

test.each<[number, string | undefined, number, number]>([
  [10_000, "0", 20, 0],
  [MIN_FILES_FOR_WORKERS - 1, undefined, 20, 0],
  [MIN_FILES_FOR_WORKERS, undefined, 20, 2],
  [1_000, undefined, 20, 4],
  [5_000, undefined, 20, 8],
  [5_000, "3", 20, 3],
  [5_000, undefined, 4, 3],
  [5_000, "", 2, 0],
  [100_000, undefined, 20, 19],
  [100_000, "40", 20, 40],
])("%p files to extract with the setting %p on %p cores start %p workers", (fileCount, setting, coreCount, expectedCount) => {
  const workerLimit = workerLimitOf(setting, coreCount);
  expect(workerCountFor(fileCount, workerLimit)).toBe(expectedCount);
  expect(workerCountFor(fileCount, workerLimit)).toBeLessThanOrEqual(workerLimit);
});

test("a file failing in a worker comes back failed and uncached, while every other file is extracted", async () => {
  const faultPaths = ["src/extraction-throws.ts", "src/worker-dies.ts"];
  const inputs = inputsWithFaults(typeScriptInputs(ENOUGH_FILES_FOR_TWO_WORKERS), ...faultPaths);
  const store = temporaryStore();
  const cache = openExtractionCache(store);

  const extractions = await extractAll(requestsOf(inputs), cache, FAULTY_WORKER_ENTRY);

  const expected = await extractOnCallingThread(inputs.filter((input) => !faultPaths.includes(input.path)));
  for (const path of faultPaths) expected.set(path, { outcome: "failed", definitions: [], imports: [] });
  expect(Object.fromEntries(extractions)).toEqual(Object.fromEntries(expected));
  const isCached = ({ path, content }: AnalysisInput) => existsSync(cacheEntryPath(store, content, unitFor(path)!));
  expect(inputs.filter(isCached).map((input) => input.path)).toEqual(inputs.map((input) => input.path).filter((path) => !faultPaths.includes(path)));
});

test("a grammar_unavailable in a worker rejects the call with that code", async () => {
  const inputs = inputsWithFaults(unparsedInputs(ENOUGH_FILES_FOR_TWO_WORKERS), "src/grammar-missing.ts");
  const call = extractAll(requestsOf(inputs), openExtractionCache(null), FAULTY_WORKER_ENTRY);
  await expect(call).rejects.toMatchObject({ code: "grammar_unavailable" });
});

test.each<[string, () => void]>([
  ["a worker entry that cannot load", () => {}],
  ["a host without Worker", () => Reflect.deleteProperty(globalThis, "Worker")],
])("%s leaves the call to the calling thread", async (_case, breakHost) => {
  const inputs = typeScriptInputs(ENOUGH_FILES_FOR_TWO_WORKERS);
  const expected = await extractOnCallingThread(inputs);
  breakHost();
  const extractions = await extractAll(requestsOf(inputs), openExtractionCache(null), MISSING_WORKER_ENTRY);
  expect(Object.fromEntries(extractions)).toEqual(Object.fromEntries(expected));
});

test.each(["-1", "two", "1.5", " 2"])("the setting %p rejects with invalid_setting", async (value) => {
  const call = analyseWith(value, mixedInputs(1));
  await expect(call).rejects.toBeInstanceOf(RepoMapError);
  await expect(call).rejects.toMatchObject({ code: "invalid_setting" });
});

test("no worker a call started is alive once the call settles, resolved or rejected", () => {
  const ordinaryInputs = unparsedInputs(ENOUGH_FILES_FOR_TWO_WORKERS);
  const settleThreeCalls = `
    import { openExtractionCache } from ${JSON.stringify(join(import.meta.dir, "cache.ts"))};
    import { unitFor } from ${JSON.stringify(join(import.meta.dir, "languages/index.ts"))};
    import { extractAll } from ${JSON.stringify(join(import.meta.dir, "pool.ts"))};
    const requestsOf = (inputs) => inputs.map((input) => ({ ...input, unit: unitFor(input.path) }));
    const entry = new URL(${JSON.stringify(FAULTY_WORKER_ENTRY.href)});
    const cache = openExtractionCache(null);
    await extractAll(requestsOf(${JSON.stringify(ordinaryInputs)}), cache, entry);
    await extractAll(requestsOf(${JSON.stringify(inputsWithFaults(ordinaryInputs, "src/worker-dies.ts"))}), cache, entry);
    await extractAll(requestsOf(${JSON.stringify(inputsWithFaults(ordinaryInputs, "src/grammar-missing.ts"))}), cache, entry).catch(() => {});
  `;
  const child = Bun.spawnSync(["bun", "-e", settleThreeCalls], {
    env: { ...process.env, [WORKERS_SETTING]: "2" },
    timeout: SUBPROCESS_TIMEOUT_MS,
  });
  expect(child.signalCode ?? null).toBeNull();
  expect(child.exitCode).toBe(0);
  // Bun's default 5 s per test could end the child on a loaded machine before its own limit.
}, SUBPROCESS_TIMEOUT_MS + 5_000);
