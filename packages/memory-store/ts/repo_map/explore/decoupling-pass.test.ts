/**
 * Tests of ./decoupling-pass.ts on a temporary git repository and store, with a fake `factory` command.
 *
 * - The fake factory plays a scout within its `scouts.start`: it reads its folders from the concern, logs both, and fails
 *   or answers the planned findings
 * - `scouts.get` always fails, so a scout an aborted run left open may still run
 * - Two folders hold a large file, so that the folders do not fit one scout
 */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { chmodSync, existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { readFindings } from "memory-store/exploration";
import { cleanUpTestWorld, commitAll, createRepository, createTemporaryDirectory, writeRepositoryFile } from "../module-map/test-support.ts";
import { resolveStore, type ResolvedStore } from "../store.ts";
import { exploreDecoupling, planDecoupling } from "./decoupling-pass.ts";
import { explorationPath, openRunExploration } from "./findings.ts";
import { recordStartedScout } from "./records.ts";
import type { ExplorePassOptions } from "./types.ts";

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
  title: "The page reads the internals of the api", kind: "structure", area: "src", file: "src/web/page.ts", line: 1,
  evidence: "it imports deep", proposed_change: "import the entry file", expected_gain: "deep can move", added_complexity: "none",
  rank: "medium", boundary: ["src/web", "src/api"],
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
}

const savedStoreRoot = process.env.MEMORY_STORE_ROOT;
let world: string;
let repositoryDir: string;
let store: ResolvedStore;

beforeEach(async () => {
  world = createTemporaryDirectory();
  process.env.MEMORY_STORE_ROOT = createTemporaryDirectory();
  writeFileSync(join(world, "factory"), fakeFactorySource());
  chmodSync(join(world, "factory"), 0o755);
  writePlan({});

  repositoryDir = createRepository();
  for (const [path, content] of Object.entries(REPOSITORY_FILES)) writeRepositoryFile(repositoryDir, path, content);
  commitAll(repositoryDir, "first");
  store = await resolveStore(repositoryDir);
});

afterEach(() => {
  if (savedStoreRoot === undefined) delete process.env.MEMORY_STORE_ROOT;
  else process.env.MEMORY_STORE_ROOT = savedStoreRoot;
  cleanUpTestWorld();
});

test("every coupled folder goes to one scout with its facts, and the findings are kept with their boundary", async () => {
  writePlan({ finding: FINDING });

  const outcome = await exploreDecoupling(await options());

  const scouts = startedScouts();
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
}, TEST_TIMEOUT_MS);

test("a second run of the exploration starts no scout", async () => {
  await exploreDecoupling(await options());
  const startedCount = startedScouts().length;

  expect(await exploreDecoupling(await options())).toMatchObject({ examined: [], alreadyExamined: COUPLED_FOLDERS, unexamined: [], scoutRuns: [] });
  expect(startedScouts()).toHaveLength(startedCount);
}, TEST_TIMEOUT_MS);

test("two explorations that examine the same folders send different requests", async () => {
  await exploreDecoupling(await options());
  const firstScouts = startedScouts();

  await exploreDecoupling(await options("second"));
  const secondScouts = startedScouts().slice(firstScouts.length);

  expect(folderGroupsInAnyStartOrder(secondScouts)).toEqual(folderGroupsInAnyStartOrder(firstScouts));
  const concerns = [...firstScouts, ...secondScouts].map(({ concern }) => concern);
  expect(new Set(concerns).size).toBe(concerns.length);
}, TEST_TIMEOUT_MS);

test("after a scout failed the next run gives only its folders to a scout", async () => {
  writePlan({ failingFolder: "lib" });
  const failedOutcome = await exploreDecoupling(await options());
  const failedFolders = scoutOf("lib").folders;
  expect(failedOutcome.unexamined.map(({ name }) => name)).toEqual(failedFolders);
  const startedCount = startedScouts().length;

  writePlan({});
  const outcome = await exploreDecoupling(await options());

  expect(startedScouts().slice(startedCount).map(({ folders }) => folders)).toEqual([failedFolders]);
  expect(outcome).toMatchObject({ examined: failedFolders, unexamined: [] });
}, TEST_TIMEOUT_MS);

test("a folder whose scout of an aborted run may still run gets no other one", async () => {
  const runOptions = await options();
  await recordStartedScout(store, { scoutId: "open-scout", exploration: runOptions.exploration, job: { kind: "decoupling", folders: ["lib"] } });

  const outcome = await exploreDecoupling(runOptions);

  expect(outcome.unexamined.map(({ name }) => name)).toEqual(["lib"]);
  expect(startedScouts().flatMap(({ folders }) => folders)).not.toContain("lib");
}, TEST_TIMEOUT_MS);

test("a scope limits the folders but not the other side of a fact", async () => {
  const outcome = await exploreDecoupling({ ...(await options()), scope: ["src/web"] });

  expect(outcome.examined).toEqual(["src/web"]);
  expect(startedScouts().map(({ folders }) => folders)).toEqual([["src/web"]]);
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
  expect(startedScouts()).toEqual([]);
  await expect(readFindings(exploration)).rejects.toThrow();
}, TEST_TIMEOUT_MS);

/** Starts the exploration when it is missing, as `populate` does before the pass. */
async function options(explorationName = EXPLORATION_NAME): Promise<ExplorePassOptions> {
  const exploration = await openRunExploration(store, explorationName);
  return { repositoryDir, factoryCommand: join(world, "factory"), workDirectory: join(world, "work"), scope: [], exploration };
}

function writePlan(plan: FakePlan): void {
  writeFileSync(join(world, "plan.json"), JSON.stringify(plan));
}

/** In start order. */
function startedScouts(): StartedScout[] {
  const logPath = join(world, "started.jsonl");
  if (!existsSync(logPath)) return [];
  return readFileSync(logPath, "utf8").trim().split("\n").map((line) => JSON.parse(line) as StartedScout);
}

/** The folders of each scout, sorted by group: the scouts of one run start in parallel, so their order is arbitrary. */
function folderGroupsInAnyStartOrder(scouts: StartedScout[]): string[] {
  return scouts.map(({ folders }) => folders.join(", ")).sort();
}

/** The first scout given `folder`. */
function scoutOf(folder: string): StartedScout {
  const scout = startedScouts().find(({ folders }) => folders.includes(folder));
  if (scout === undefined) throw new Error(`no scout was given ${folder}`);
  return scout;
}

/** A bun script playing `factory scouts.start`; the path of the test world is baked in. */
function fakeFactorySource(): string {
  return `#!${process.execPath}
import { appendFileSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";

if (process.argv[2] === "scouts.get") process.exit(1);
const world = ${JSON.stringify(world)};
const plan = JSON.parse(readFileSync(join(world, "plan.json"), "utf8"));
const { concern } = JSON.parse(await Bun.stdin.text());
const [folderList] = concern.match(/^- .*(\\n- .*)*/m);
const folders = folderList.split("\\n").map((line) => line.slice(2));
appendFileSync(join(world, "started.jsonl"), JSON.stringify({ folders, concern }) + "\\n");

const isFailing = folders.includes(plan.failingFolder);
const isFinder = plan.finding !== undefined && folders.includes(dirname(plan.finding.file));
const block = JSON.stringify({ findings: isFinder ? [plan.finding] : [] });
const report = ["RESULT", "done", "ANSWERS", "\`\`\`json", block, "\`\`\`"].join("\\n");
const scout = { id: crypto.randomUUID(), state: isFailing ? "failed" : "done", error: null, interrupted: false, usage: null, report };
console.log(JSON.stringify({ result: { scout } }));
`;
}
