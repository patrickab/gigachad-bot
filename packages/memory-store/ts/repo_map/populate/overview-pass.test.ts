/**
 * Tests of ./overview-pass.ts on a temp git repository with a fake factory command.
 *
 * - The fake factory plays a scout: it writes a structured overview through repo-map's writeOverview for every
 *   directory of its `writes` param, following a plan file of the test; it logs each call's params, the text of its
 *   part files and its start and end time
 * - repo-map's store root points at a temp directory (MEMORY_STORE_ROOT); no real scout runs
 * - An overview's staleness baseline holds its children's overviews, so a test writes children before their parents
 */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { chmodSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { readRepository, repoStoreName, writeOverview } from "../index.ts";
import { predictOverviewGroups, writeOverviews, type OverviewGroupOutcome } from "./overview-pass.ts";
import { depthOf } from "./overview-views.ts";

const TEST_TIMEOUT_MS = 60_000;
const LARGE_TARGET_TOKENS = 1_000_000;
const AUTHOR = { role: "coder", id: "test" };

/** What the fake factory does; directories as repo-map paths, the root "". */
interface FakePlan {
  /** Not written on a first run, written on the retry. */
  omitOnFirstRun?: string[];
  /** Never written. */
  omitAlways?: string[];
}

interface LoggedCall {
  params: { concern: string; repo: string; writes?: string[] };
  partsText: string;
  startedMs: number;
  endedMs: number;
}

let world: string;
let repositoryDir: string;
let workDirectory: string;
let callLogDirectory: string;
let planPath: string;
let fakeFactoryPath: string;
const savedStoreRoot = process.env.MEMORY_STORE_ROOT;

beforeEach(() => {
  world = mkdtempSync(join(tmpdir(), "overview-pass-test-"));
  repositoryDir = join(world, "repository");
  workDirectory = join(world, "work");
  callLogDirectory = join(world, "calls");
  planPath = join(world, "plan.json");
  const binDirectory = join(world, "bin");
  const storeRoot = join(world, "store");
  for (const directory of [repositoryDir, workDirectory, callLogDirectory, binDirectory, storeRoot]) mkdirSync(directory);
  fakeFactoryPath = writeFakeFactory(binDirectory);
  process.env.MEMORY_STORE_ROOT = storeRoot;
  writePlan({});
});

afterEach(() => {
  if (savedStoreRoot === undefined) delete process.env.MEMORY_STORE_ROOT;
  else process.env.MEMORY_STORE_ROOT = savedStoreRoot;
  rmSync(world, { recursive: true, force: true });
});

describe("writeOverviews", () => {
  test("every directory without a structured current overview gets one, a free-prose one included", async () => {
    createRepository(["top.ts", "a/x.ts", "a/b/y.ts", "c/z.ts"]);
    await writeTestOverview("c", { text: "Free prose." });

    const outcomes = await runPass();

    expect(outcomes.flatMap((outcome) => outcome.missed)).toEqual([]);
    expect(await directoriesNeedingOverview()).toEqual([]);
    const { directories } = await readRepository(repositoryDir);
    const summaries = Object.fromEntries(directories.map((directory) => [directory.path, directory.overview?.parts.summary]));
    expect(summaries).toEqual({ "": "Scout summary of ''", a: "Scout summary of 'a'", "a/b": "Scout summary of 'a/b'", c: "Scout summary of 'c'" });
  }, TEST_TIMEOUT_MS);

  test("a depth starts after the depth below returned; a parent's parts show its child's new summary", async () => {
    createRepository(["top.ts", "a/x.ts", "a/b/y.ts", "a/e/w.ts", "c/z.ts"]);

    await runPass({ targetTokens: 1 });

    const calls = loggedCalls();
    const depthOfCall = (call: LoggedCall): number => depthOf(directoryOfWrites(call.params.writes![0]));
    for (const call of calls) {
      const callsBelow = calls.filter((other) => depthOfCall(other) > depthOfCall(call));
      for (const callBelow of callsBelow) expect(call.startedMs).toBeGreaterThanOrEqual(callBelow.endedMs);
    }
    const parentCall = calls.find((call) => call.params.writes?.[0] === "a")!;
    expect(parentCall.partsText).toContain("Scout summary of 'a/b'");
    expect(parentCall.partsText).toContain("Scout summary of 'a/e'");
  }, TEST_TIMEOUT_MS);

  test("the factory gets as writes exactly its group's directories, the root as '.'", async () => {
    createRepository(["top.ts", "a/x.ts", "a/b/y.ts", "c/z.ts"]);

    await runPass();

    const writesOfCalls = loggedCalls().map((call) => call.params.writes).sort();
    expect(writesOfCalls).toEqual([["."], ["a", "c"], ["a/b"]]);
  }, TEST_TIMEOUT_MS);

  test("every overviews request carries writes", async () => {
    createRepository(["top.ts", "a/x.ts"]);

    await runPass();

    for (const call of loggedCalls()) expect(call.params.writes).toBeDefined();
  }, TEST_TIMEOUT_MS);

  test("a directory left out gets exactly one retry asking only for it, then is missed; written overviews stay", async () => {
    createRepository(["a/b/y.ts", "a/e/w.ts", "f/g/v.ts"]);
    writePlan({ omitAlways: ["a/b"], omitOnFirstRun: ["f/g"] });

    const outcomes = await runPass();

    const deepestOutcome = outcomes.find((outcome) => outcome.group.depth === 2)!;
    expect(deepestOutcome.written).toEqual(["a/e", "f/g"]);
    expect(deepestOutcome.missed).toEqual(["a/b"]);
    expect(deepestOutcome.scoutRuns).toHaveLength(2);
    const writesOfDepthTwo = loggedCalls()
      .map((call) => call.params.writes!)
      .filter((writes) => depthOf(writes[0]) === 2);
    expect(writesOfDepthTwo).toContainEqual(["a/b", "f/g"]);
    expect(writesOfDepthTwo).toHaveLength(2);
    expect(await directoriesNeedingOverview()).toEqual(["a/b"]);
  }, TEST_TIMEOUT_MS);

  test("a tree of current structured overviews starts no scout", async () => {
    createRepository(["top.ts", "a/x.ts", "a/b/y.ts"]);
    for (const directory of ["a/b", "a", ""]) await writeTestOverview(directory);

    const outcomes = await runPass();

    expect(outcomes).toEqual([]);
    expect(loggedCalls()).toEqual([]);
  }, TEST_TIMEOUT_MS);

  test("under rewrite every directory is asked; one whose overview keeps its version is missed", async () => {
    createRepository(["top.ts", "a/x.ts", "a/b/y.ts", "c/z.ts"]);
    for (const directory of ["a/b", "a", "c", ""]) await writeTestOverview(directory);
    writePlan({ omitAlways: ["c"] });

    const outcomes = await runPass({ isRewrite: true });

    const askedDirectories = outcomes.flatMap((outcome) => outcome.group.directories.map((directory) => directory.path)).sort();
    expect(askedDirectories).toEqual(["", "a", "a/b", "c"]);
    expect(outcomes.flatMap((outcome) => outcome.missed)).toEqual(["c"]);
    expect(outcomes.flatMap((outcome) => outcome.written).sort()).toEqual(["", "a", "a/b"]);
  }, TEST_TIMEOUT_MS);

  test("a smaller target gives more scouts at one depth", async () => {
    createRepository(["a/x.ts", "b/y.ts", "c/z.ts"]);
    const scoutsAtDepthOne = (outcomes: OverviewGroupOutcome[]): number =>
      outcomes.filter((outcome) => outcome.group.depth === 1).length;

    const largeTargetOutcomes = await runPass();
    for (const directory of ["a", "b", "c", ""]) await writeTestOverview(directory, { text: "Free prose again." });
    const smallTargetOutcomes = await runPass({ targetTokens: 1 });

    expect(scoutsAtDepthOne(largeTargetOutcomes)).toBe(1);
    expect(scoutsAtDepthOne(smallTargetOutcomes)).toBe(3);
  }, TEST_TIMEOUT_MS);
});

describe("predictOverviewGroups", () => {
  test("lists the deepest depth first and includes the ancestors of a directory that needs an overview", async () => {
    createRepository(["top.ts", "a/x.ts", "a/b/y.ts", "c/z.ts"]);
    for (const directory of ["a", "c", ""]) await writeTestOverview(directory);

    const groups = await predictOverviewGroups(repositoryDir, LARGE_TARGET_TOKENS, false, []);

    expect(groups.map((group) => group.depth)).toEqual([2, 1, 0]);
    expect(groups.map((group) => group.index)).toEqual([1, 2, 3]);
    expect(groups.map((group) => group.directories.map((directory) => directory.path))).toEqual([["a/b"], ["a"], [""]]);
    expect(loggedCalls()).toEqual([]);
  }, TEST_TIMEOUT_MS);
});

function runPass(overrides: { targetTokens?: number; isRewrite?: boolean } = {}): Promise<OverviewGroupOutcome[]> {
  return writeOverviews({
    scope: [],
    repositoryDir,
    targetTokens: overrides.targetTokens ?? LARGE_TARGET_TOKENS,
    isRewrite: overrides.isRewrite ?? false,
    workDirectory: mkdtempSync(join(workDirectory, "run-")),
    factoryCommand: fakeFactoryPath,
  });
}

function directoryOfWrites(writesEntry: string): string {
  return writesEntry === "." ? "" : writesEntry;
}

/** Commits one small file per path into the repository. */
function createRepository(paths: string[]): void {
  git("init", "-q");
  git("config", "user.name", "Test");
  git("config", "user.email", "test@example.com");
  for (const path of paths) {
    const filePath = join(repositoryDir, path);
    mkdirSync(dirname(filePath), { recursive: true });
    writeFileSync(filePath, `export const value = "${path}";\n`);
  }
  git("add", "-A");
  git("commit", "-q", "-m", "files");
}

function git(...args: string[]): void {
  const result = Bun.spawnSync(["git", ...args], { cwd: repositoryDir });
  if (result.exitCode !== 0) throw new Error(`git ${args.join(" ")}: ${result.stderr.toString()}`);
}

/** Writes a structured overview, or free prose when `text` is given, over whatever the directory has now. */
async function writeTestOverview(directory: string, content: { text?: string } = {}): Promise<void> {
  const store = await repoStoreName(repositoryDir);
  const { directories } = await readRepository(repositoryDir);
  const base = directories.find((view) => view.path === directory)?.overview?.version ?? null;
  const overviewContent = content.text === undefined
    ? { parts: { summary: `Test summary of '${directory}'`, description: "Written by the test." } }
    : { text: content.text };
  const result = await writeOverview({ store, repositoryDir, directory, base, author: AUTHOR, ...overviewContent });
  if (!result.ok) throw new Error(`overview of "${directory}" not written`);
}

async function directoriesNeedingOverview(): Promise<string[]> {
  const { directories } = await readRepository(repositoryDir);
  const isStructuredAndCurrent = (overview: (typeof directories)[number]["overview"]): boolean =>
    overview !== null && overview.parts.summary !== null && overview.stale.length === 0;
  return directories.filter((directory) => !isStructuredAndCurrent(directory.overview)).map((directory) => directory.path);
}

function writePlan(plan: FakePlan): void {
  writeFileSync(planPath, JSON.stringify(plan));
}

function loggedCalls(): LoggedCall[] {
  return readdirSync(callLogDirectory).map((name) => JSON.parse(readFileSync(join(callLogDirectory, name), "utf8")) as LoggedCall);
}

/** A bun script playing `factory scouts.start - --call`; paths of the test world are baked in. */
function writeFakeFactory(binDirectory: string): string {
  const repoMapEntry = join(import.meta.dir, "../index.ts");
  const script = `#!${process.execPath}
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { readRepository, repoStoreName, writeOverview } from ${JSON.stringify(repoMapEntry)};

const startedMs = Date.now();
const callId = crypto.randomUUID();
const params = JSON.parse(await Bun.stdin.text());
const plan = JSON.parse(readFileSync(${JSON.stringify(planPath)}, "utf8"));
const partPaths = [...params.concern.matchAll(/^- (\\S*part-\\d+\\.txt)$/gm)].map((match) => match[1]);
const partsText = partPaths.map((partPath) => readFileSync(partPath, "utf8")).join("");
const isRetry = partPaths[0].includes("-retry/");

const omitted = new Set([...(plan.omitAlways ?? []), ...(isRetry ? [] : plan.omitOnFirstRun ?? [])]);
const store = await repoStoreName(params.repo);
for (const writesEntry of params.writes) {
  const directory = writesEntry === "." ? "" : writesEntry;
  if (omitted.has(directory)) continue;
  const { directories } = await readRepository(params.repo);
  const base = directories.find((view) => view.path === directory)?.overview?.version ?? null;
  const parts = { summary: "Scout summary of '" + directory + "'", description: "Written by the fake scout." };
  const result = await writeOverview({ store, repositoryDir: params.repo, directory, base, author: { role: "scout", id: "fake" }, parts });
  if (!result.ok) throw new Error("overview of " + directory + " refused");
}

const scout = { id: callId, state: "done", error: null, interrupted: false, usage: null, report: null };
writeFileSync(join(${JSON.stringify(callLogDirectory)}, callId + ".json"), JSON.stringify({ params, partsText, startedMs, endedMs: Date.now() }));
console.log(JSON.stringify({ result: { scout, timedOut: false, joined: false } }));
`;
  const scriptPath = join(binDirectory, "fake-factory");
  writeFileSync(scriptPath, script);
  chmodSync(scriptPath, 0o755);
  return scriptPath;
}
