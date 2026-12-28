/**
 * Tests of ./decoupling-pass.ts on a temporary git repository and store, with a `factory` played within the
 * test's process.
 *
 * - The played factory's scout ends within its `scouts.start`: it reads its folders from the concern, logs both, and fails
 *   or answers the planned findings, typed
 * - `scouts.get` always fails, so a scout an aborted run left open may still run
 * - Two folders hold a large file, so that the folders do not fit one scout
 */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { readFindings } from "memory-store/exploration";
import { cleanUpTestWorld, commitAll, createCommittedRepository, createTemporaryDirectory, writeRepositoryFile } from "../module-map/test-support.ts";
import { finishedScoutReply, listedItemsOf, playFactory, typedAnswer, type FactoryCall, type FactoryReply } from "../populate/test-support.ts";
import { resolveStore, type ResolvedStore } from "../store.ts";
import { decouplingPass } from "./decoupling-pass.ts";
import { explorationPath, openRunExploration } from "./findings.ts";
import { recordStartedScout } from "./records.ts";
import type { ExplorePassOptions } from "./types.ts";

const { run: exploreDecoupling, plan: planDecoupling } = decouplingPass;

const TEST_TIMEOUT_MS = 60_000;
const EXPLORATION_NAME = "first";
const LARGE_COMMENT = `// ${"x".repeat(240_000)}\n`;
const COUPLED_FOLDERS = ["lib", "src/api", "src/api/inner", "src/web"];
const REPOSITORY_FILES = {
  "lib/base.ts": `import "../src/web/page";\n${LARGE_COMMENT}`,
  "src/api/index.ts": 'export { deep } from "./inner/deep";\n',
  "src/api/inner/deep.ts": "export const deep = 1;\n",
  "src/web/page.ts": `import { deep } from "../api/inner/deep";\n${LARGE_COMMENT}`,
  "alone/file.ts": "export const alone = 1;\n",
};
const FINDING = {
  title: "The page reads the internals of the api", category: "structure", impact: "medium", area: "src",
  problem: "it imports deep", evidence: [{ file: "src/web/page.ts", line: 1 }], boundary: ["src/web", "src/api"],
};

interface FakePlan {
  /** The scout given this folder fails. */
  failingFolder?: string;
  /** What the scout given the folder of its `file` answers; the others find nothing. */
  finding?: typeof FINDING;
}

interface StartedScout {
  folders: string[];
  concern: string;
  id: string;
  /** The name of the contract it was asked by. */
  contract?: string;
}

const savedStoreRoot = process.env.MEMORY_STORE_ROOT;
let world: string;
let repositoryDir: string;
let store: ResolvedStore;
let scoutPlan: FakePlan;
/** In start order. */
let startedScouts: StartedScout[];

beforeEach(async () => {
  world = createTemporaryDirectory();
  process.env.MEMORY_STORE_ROOT = createTemporaryDirectory();
  scoutPlan = {};
  startedScouts = [];
  playFactory(join(world, "factory"), examineByPlan);

  repositoryDir = createCommittedRepository(REPOSITORY_FILES).repositoryDir;
  store = await resolveStore(repositoryDir);
});

afterEach(() => {
  if (savedStoreRoot === undefined) delete process.env.MEMORY_STORE_ROOT;
  else process.env.MEMORY_STORE_ROOT = savedStoreRoot;
  cleanUpTestWorld();
});

test("every coupled folder goes to one scout with its facts, and the findings are kept with their boundary", async () => {
  scoutPlan = { finding: FINDING };

  const outcome = await exploreDecoupling(await options());

  const scouts = startedScouts;
  expect(scouts.length).toBeGreaterThan(1);
  expect(scouts.flatMap(({ folders }) => folders).sort()).toEqual(COUPLED_FOLDERS);
  for (const folder of ["src/web", "src/api", "src/api/inner"]) {
    expect(scoutOf(folder).concern).toContain("src/web/page.ts -> src/api/inner/deep.ts, past src/api/index.ts");
  }
  expect(scoutOf("lib").concern).toContain("lib -> src/web: 1 file imports");
  expect(scoutOf("lib").concern).not.toContain("src/api/inner/deep.ts");

  expect(outcome).toMatchObject({ alreadyExamined: [], unexamined: [], findingCount: 1 });
  expect(outcome.examined.sort()).toEqual(COUPLED_FOLDERS);
  expect(await readFindings(explorationPath(store, EXPLORATION_NAME))).toMatchObject([FINDING]);
  const [addition] = readFileSync(join(store.directory, "explorations", EXPLORATION_NAME, "findings.jsonl"), "utf8").split("\n");
  expect(JSON.parse(addition!)).toMatchObject({ op: "add", by: `scout:${scoutOf("src/web").id}` });
  expect(new Set(scouts.map(({ contract }) => contract))).toEqual(new Set(["code_findings"]));
}, TEST_TIMEOUT_MS);

test("a second run of the exploration starts no scout", async () => {
  await exploreDecoupling(await options());
  const startedCount = startedScouts.length;

  expect(await exploreDecoupling(await options())).toMatchObject({ examined: [], alreadyExamined: COUPLED_FOLDERS, unexamined: [], scoutRuns: [] });
  expect(startedScouts).toHaveLength(startedCount);
}, TEST_TIMEOUT_MS);

test("two explorations that examine the same folders send different requests", async () => {
  await exploreDecoupling(await options());
  const firstScouts = [...startedScouts];

  await exploreDecoupling(await options("second"));
  const secondScouts = startedScouts.slice(firstScouts.length);

  expect(folderGroupsInAnyStartOrder(secondScouts)).toEqual(folderGroupsInAnyStartOrder(firstScouts));
  const concerns = [...firstScouts, ...secondScouts].map(({ concern }) => concern);
  expect(new Set(concerns).size).toBe(concerns.length);
}, TEST_TIMEOUT_MS);

test("after a scout failed the next run gives only its folders to a scout", async () => {
  scoutPlan = { failingFolder: "lib" };
  const failedOutcome = await exploreDecoupling(await options());
  const failedFolders = scoutOf("lib").folders;
  expect(failedOutcome.unexamined.map(({ name }) => name)).toEqual(failedFolders);
  const startedCount = startedScouts.length;

  scoutPlan = {};
  const outcome = await exploreDecoupling(await options());

  expect(startedScouts.slice(startedCount).map(({ folders }) => folders)).toEqual([failedFolders]);
  expect(outcome).toMatchObject({ examined: failedFolders, unexamined: [] });
}, TEST_TIMEOUT_MS);

test("a folder whose scout of an aborted run may still run gets no other one", async () => {
  const runOptions = await options();
  await recordStartedScout(store, { scoutId: "open-scout", exploration: runOptions.exploration, job: { kind: "decoupling", folders: ["lib"] } });

  const outcome = await exploreDecoupling(runOptions);

  expect(outcome.unexamined.map(({ name }) => name)).toEqual(["lib"]);
  expect(startedScouts.flatMap(({ folders }) => folders)).not.toContain("lib");
}, TEST_TIMEOUT_MS);

test("a scope limits the folders but not the other side of a fact", async () => {
  const outcome = await exploreDecoupling({ ...(await options()), scope: ["src/web"] });

  expect(outcome.examined).toEqual(["src/web"]);
  expect(startedScouts.map(({ folders }) => folders)).toEqual([["src/web"]]);
  expect(scoutOf("src/web").concern).toContain("lib/base.ts -> src/web/page.ts");
}, TEST_TIMEOUT_MS);

test("many facts are delivered in files, a long list of imports shortened with its count", async () => {
  const importLines: string[] = [];
  for (let index = 100; index < 200; index += 1) {
    writeRepositoryFile(repositoryDir, `many/folder${index}/part.ts`, "export const part = 1;\n");
    writeRepositoryFile(repositoryDir, `wide/part${index}.ts`, "export const part = 1;\n");
    importLines.push(`import "../many/folder${index}/part";\n`, `import "../wide/part${index}";\n`);
  }
  writeRepositoryFile(repositoryDir, "hub/all.ts", importLines.join(""));
  commitAll(repositoryDir, "hub");

  await exploreDecoupling({ ...(await options()), scope: ["hub"] });

  const deliveredFile = scoutOf("hub").concern.match(/^- (\/.*facts-001\.txt)$/m)?.[1];
  const factsText = readFileSync(deliveredFile!, "utf8");
  expect(factsText).toContain("hub -> many/folder199: 1 file imports");
  expect(factsText).toContain("hub -> wide: 100 file imports");
  expect(factsText.match(/-> wide\/part/g)!.length).toBeLessThan(100);
}, TEST_TIMEOUT_MS);

test("the plan starts nothing and works before the exploration exists", async () => {
  const exploration = explorationPath(store, EXPLORATION_NAME);

  const plan = await planDecoupling({ repositoryDir, scope: [], exploration });

  expect(plan.alreadyExamined).toEqual([]);
  expect(plan.groups.flat().sort()).toEqual(COUPLED_FOLDERS);
  expect(startedScouts).toEqual([]);
  await expect(readFindings(exploration)).rejects.toThrow();
}, TEST_TIMEOUT_MS);

/** Starts the exploration when it is missing, as `populate` does before the pass. */
async function options(explorationName = EXPLORATION_NAME): Promise<ExplorePassOptions> {
  const exploration = await openRunExploration(store, explorationName);
  return { repositoryDir, factoryCommand: join(world, "factory"), workDirectory: join(world, "work"), scope: [], exploration };
}

/** The folders of each scout, sorted by group: the scouts of one run start in parallel, so their order is arbitrary. */
function folderGroupsInAnyStartOrder(scouts: StartedScout[]): string[] {
  return scouts.map(({ folders }) => folders.join(", ")).sort();
}

/** The first scout given `folder`. */
function scoutOf(folder: string): StartedScout {
  const scout = startedScouts.find(({ folders }) => folders.includes(folder));
  if (scout === undefined) throw new Error(`no scout was given ${folder}`);
  return scout;
}

async function examineByPlan({ params }: FactoryCall): Promise<FactoryReply> {
  const { failingFolder, finding } = scoutPlan;
  const folders = listedItemsOf(params);
  const id = `scout-${startedScouts.length + 1}`;
  startedScouts.push({ folders, concern: params.task, id, contract: params.answer });

  const isFailing = failingFolder !== undefined && folders.includes(failingFolder);
  const isFinder = finding !== undefined && folders.includes(dirname(finding.evidence[0]!.file));
  return finishedScoutReply({ id, state: isFailing ? "failed" : "done", ...typedAnswer({ findings: isFinder ? [finding] : [] }) });
}
