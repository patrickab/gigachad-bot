/**
 * Tests of ./overview-pass.ts on a temp git repository with a fake factory command.
 *
 * - The fake factory plays an overviews scout (./test-support.ts) following the test's plan; each call's params, the
 *   text of its part files and its start and end time are kept
 * - repo-map's store root points at a temp directory (MEMORY_STORE_ROOT); no real scout runs
 * - An overview's staleness baseline holds its children's overviews, so a test writes children before their parents
 */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { readRepository, repoStoreName, writeOverview } from "../index.ts";
import { cleanUpTestWorld, commitAll, createCommittedRepository, createTemporaryDirectory, writeRepositoryFile } from "../module-map/test-support.ts";
import { depthOf } from "../scouting/directory-views.ts";
import {
  needsOverview,
  predictedOverviewCandidates,
  predictOverviewGroups,
  writeOverviews,
  type OverviewGroupOutcome,
} from "./overview-pass.ts";
import {
  finishedScoutReply,
  isRetry,
  partPathsOf,
  startFakeFactory,
  writeScoutOverviews,
  type FactoryCall,
  type FactoryReply,
  type FakeFactory,
  type ScoutParams,
} from "./test-support.ts";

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
  params: ScoutParams;
  partsText: string;
  startedMs: number;
  endedMs: number;
}

let repositoryDir: string;
let workDirectory: string;
let fakeFactoryPath: string;
let fakeFactory: FakeFactory;
let plan: FakePlan;
let calls: LoggedCall[];
const savedStoreRoot = process.env.MEMORY_STORE_ROOT;

beforeEach(() => {
  const world = createTemporaryDirectory();
  workDirectory = join(world, "work");
  const storeRoot = join(world, "store");
  for (const directory of [workDirectory, storeRoot]) mkdirSync(directory);
  plan = {};
  calls = [];
  fakeFactoryPath = join(world, "fake-factory");
  fakeFactory = startFakeFactory(fakeFactoryPath, replyByPlan);
  process.env.MEMORY_STORE_ROOT = storeRoot;
});

afterEach(async () => {
  await fakeFactory.stop();
  if (savedStoreRoot === undefined) delete process.env.MEMORY_STORE_ROOT;
  else process.env.MEMORY_STORE_ROOT = savedStoreRoot;
  cleanUpTestWorld();
});

test("needsOverview: true without an overview, with free prose or a stale one; false for a current structured one", async () => {
  createRepository(["missing/a.ts", "prose/b.ts", "stale/c.ts", "current/d.ts"]);
  await writeTestOverview("prose", { text: "Free prose." });
  await writeTestOverview("stale");
  await writeTestOverview("current");
  writeRepositoryFile(repositoryDir, "stale/added.ts", "export const e = 1;\n");
  commitAll(repositoryDir, "change");

  const { directories } = await readRepository(repositoryDir);
  const needByDirectory = Object.fromEntries(directories.map((directory) => [directory.path, needsOverview(directory)]));

  expect(needByDirectory).toMatchObject({ missing: true, prose: true, stale: true, current: false });
});

test("predictedOverviewCandidates: directories needing an overview and their ancestors; every directory under rewrite", async () => {
  createRepository(["top.ts", "current/a.ts", "current/inner/b.ts", "deep/c.ts", "deep/a/d.ts", "deep/a/b/e.ts"]);
  for (const directory of ["current/inner", "current", "deep/a", "deep", ""]) await writeTestOverview(directory);

  const { directories } = await readRepository(repositoryDir);

  expect(predictedOverviewCandidates(directories, false)).toEqual(["", "deep", "deep/a", "deep/a/b"]);
  expect(predictedOverviewCandidates(directories, true)).toEqual(directories.map((directory) => directory.path).sort());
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

    const writesOfCalls = calls.map((call) => call.params.writes).sort();
    expect(writesOfCalls).toEqual([["."], ["a", "c"], ["a/b"]]);
  }, TEST_TIMEOUT_MS);

  test("a directory left out gets exactly one retry asking only for it, then is missed; written overviews stay", async () => {
    createRepository(["a/b/y.ts", "a/e/w.ts", "f/g/v.ts"]);
    plan = { omitAlways: ["a/b"], omitOnFirstRun: ["f/g"] };

    const outcomes = await runPass();

    const deepestOutcome = outcomes.find((outcome) => outcome.group.depth === 2)!;
    expect(deepestOutcome.written).toEqual(["a/e", "f/g"]);
    expect(deepestOutcome.missed).toEqual(["a/b"]);
    expect(deepestOutcome.scoutRuns).toHaveLength(2);
    const writesOfDepthTwo = calls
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
    expect(calls).toEqual([]);
  }, TEST_TIMEOUT_MS);

  test("under rewrite every directory is asked; one whose overview keeps its version is missed", async () => {
    createRepository(["top.ts", "a/x.ts", "a/b/y.ts", "c/z.ts"]);
    for (const directory of ["a/b", "a", "c", ""]) await writeTestOverview(directory);
    plan = { omitAlways: ["c"] };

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
    expect(calls).toEqual([]);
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

/** Commits one small file per path into a new repository. */
function createRepository(paths: string[]): void {
  const files = Object.fromEntries(paths.map((path) => [path, `export const value = "${path}";\n`]));
  repositoryDir = createCommittedRepository(files).repositoryDir;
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

async function replyByPlan({ params }: FactoryCall): Promise<FactoryReply> {
  const startedMs = performance.now();
  const partsText = partPathsOf(params).map((partPath) => readFileSync(partPath, "utf8")).join("");
  const omittedOnThisRun = isRetry(params) ? [] : (plan.omitOnFirstRun ?? []);
  await writeScoutOverviews(params, new Set([...(plan.omitAlways ?? []), ...omittedOnThisRun]));
  calls.push({ params, partsText, startedMs, endedMs: performance.now() });
  return finishedScoutReply();
}
