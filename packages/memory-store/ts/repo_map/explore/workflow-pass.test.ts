/**
 * Tests of ./workflow-pass.ts on a temporary git repository and store, with a fake `factory` command that plays the scouts.
 *
 * - `scouts.start` answers the planned report of the workflow the concern's first line names, else the planned list
 * - `scouts.get` answers the reports of scouts an aborted run left open; any other one fails, so that scout may still run
 */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { chmodSync, existsSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { readFindings } from "memory-store/exploration";
import { cleanUpTestWorld, commitAll, createRepository, createTemporaryDirectory, writeRepositoryFile } from "../module-map/test-support.ts";
import { resolveStore, type ResolvedStore } from "../store.ts";
import { explorationPath, openRunExploration } from "./findings.ts";
import { recordStartedScout } from "./records.ts";
import type { ExplorePassOptions, Workflow } from "./types.ts";
import { exploreWorkflows, planWorkflows } from "./workflow-pass.ts";

const TEST_TIMEOUT_MS = 60_000;
const EXPLORATION_NAME = "first";
const OPEN_SCOUT = "open-scout";
const LIST = "list";
const UNUSABLE_REPORT = "no block";
const SEND: Workflow = { name: "Send a message", description: "From the box to the store.", paths: ["web/box.ts", "server/store.ts"] };
const MERGE: Workflow = { name: "Merge a wave", description: "From the command to git.", paths: ["cli/merge.ts"] };

interface FakePlan {
  /** By workflow name, and the list's under LIST; a missing one is unusable. */
  reports: Record<string, string>;
  /** By scout id. */
  openReports?: Record<string, string>;
}

interface StartedScout {
  /** LIST or the workflow's name. */
  job: string;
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

  repositoryDir = createRepository();
  for (const path of [...SEND.paths, ...MERGE.paths]) writeRepositoryFile(repositoryDir, path, "export const value = 1;\n");
  commitAll(repositoryDir, "first");
  store = await resolveStore(repositoryDir);
});

afterEach(() => {
  if (savedStoreRoot === undefined) delete process.env.MEMORY_STORE_ROOT;
  else process.env.MEMORY_STORE_ROOT = savedStoreRoot;
  cleanUpTestWorld();
});

test("each listed workflow gets one scout, its findings are stored, and a second run starts none", async () => {
  await openRunExploration(store, EXPLORATION_NAME);
  writePlan({ reports: { [LIST]: listReport(SEND, MERGE), [SEND.name]: findingsReport("Read twice"), [MERGE.name]: findingsReport("Built twice") } });

  const outcome = await exploreWorkflows(options());

  expect(outcome).toMatchObject({ listFailure: null, explored: [SEND.name, MERGE.name], alreadyExplored: [], unexplored: [], findingCount: 2 });
  expect(startedJobs()).toEqual([LIST, MERGE.name, SEND.name]);
  expect(await storedTitles()).toEqual(["Built twice", "Read twice"]);

  forgetStarts();
  expect(await exploreWorkflows(options())).toEqual({
    listFailure: null,
    explored: [],
    alreadyExplored: expect.arrayContaining([SEND.name, MERGE.name]),
    unexplored: [],
    findingCount: 0,
    scoutRuns: [],
  });
  expect(startedJobs()).toEqual([]);
}, TEST_TIMEOUT_MS);

test("after a workflow failed the next run explores that one only, from the kept list", async () => {
  await openRunExploration(store, EXPLORATION_NAME);
  writePlan({ reports: { [LIST]: listReport(SEND, MERGE), [SEND.name]: findingsReport("Read twice") } });
  const failedOutcome = await exploreWorkflows(options());
  expect(failedOutcome).toMatchObject({ explored: [SEND.name], unexplored: [{ name: MERGE.name, reason: expect.stringContaining("json block") }] });

  forgetStarts();
  writePlan({ reports: { [MERGE.name]: findingsReport("Built twice") } });

  expect(await exploreWorkflows(options())).toMatchObject({ explored: [MERGE.name], alreadyExplored: [SEND.name], unexplored: [] });
  expect(startedJobs()).toEqual([MERGE.name]);
}, TEST_TIMEOUT_MS);

const manyWorkflows = Array.from({ length: 21 }, (_, index) => ({ ...SEND, name: `Workflow ${index}` }));
const unusableLists: [string, string, string[], string][] = [
  ["no block", UNUSABLE_REPORT, [], "json block"],
  ["more than 20", listReport(...manyWorkflows), [], "at most 20"],
  ["a name used twice", listReport(SEND, { ...MERGE, name: SEND.name }), [], "more than once"],
  ["a path the repository does not have", listReport({ ...SEND, paths: ["gone.ts"] }), [], "gone.ts"],
  ["a workflow outside the scope", listReport(SEND, MERGE), ["server"], "workflows[1]"],
];
test.each(unusableLists)("an unusable list is a listFailure: %s", async (_case, report, scope, reason) => {
  await openRunExploration(store, EXPLORATION_NAME);
  writePlan({ reports: { [LIST]: report } });

  const { listFailure, ...outcome } = await exploreWorkflows(options(scope));

  expect(listFailure).toContain(reason);
  expect(outcome).toMatchObject({ explored: [], unexplored: [] });
  expect(startedJobs()).toEqual([LIST, LIST]);
  expect(startedScouts()[1].concern).toContain(listFailure!);
}, TEST_TIMEOUT_MS);

test("another scope gets a list of its own, told what is explored already", async () => {
  await openRunExploration(store, EXPLORATION_NAME);
  writePlan({ reports: { [LIST]: listReport(SEND), [SEND.name]: findingsReport("Read twice") } });
  await exploreWorkflows(options(["web", "server"]));
  await exploreWorkflows(options(["server", "web"]));
  expect(startedJobs()).toEqual([LIST, SEND.name]);

  forgetStarts();
  writePlan({ reports: { [LIST]: listReport(MERGE), [MERGE.name]: findingsReport("Built twice") } });

  expect(await exploreWorkflows(options(["cli"]))).toMatchObject({ explored: [MERGE.name], alreadyExplored: [SEND.name] });
  expect(startedScouts()[0].concern).toContain(SEND.name);
}, TEST_TIMEOUT_MS);

test("scouts an aborted run left open are collected, and one that may still run gets no second scout", async () => {
  const exploration = await openRunExploration(store, EXPLORATION_NAME);
  await recordStartedScout(store, { scoutId: "open-list", exploration, job: { kind: "workflow-list", scope: [] } });
  await recordStartedScout(store, { scoutId: OPEN_SCOUT, exploration, job: { kind: "workflow", workflow: SEND } });
  await recordStartedScout(store, { scoutId: "running-scout", exploration, job: { kind: "workflow", workflow: MERGE } });
  writePlan({ reports: {}, openReports: { "open-list": listReport(SEND, MERGE), [OPEN_SCOUT]: findingsReport("Read twice") } });

  const outcome = await exploreWorkflows(options());

  expect(outcome).toMatchObject({ listFailure: null, explored: [SEND.name], unexplored: [{ name: MERGE.name }], findingCount: 1 });
  expect(startedJobs()).toEqual([]);
  expect(await storedTitles()).toEqual(["Read twice"]);
}, TEST_TIMEOUT_MS);

test("while a scout may still list the workflows no second one is started", async () => {
  const exploration = await openRunExploration(store, EXPLORATION_NAME);
  await recordStartedScout(store, { scoutId: OPEN_SCOUT, exploration, job: { kind: "workflow-list", scope: [] } });
  writePlan({ reports: { [LIST]: listReport(SEND) } });

  expect(await exploreWorkflows(options())).toMatchObject({ listFailure: expect.stringContaining("may still run"), explored: [] });
  expect(startedJobs()).toEqual([]);
}, TEST_TIMEOUT_MS);

test("the plan starts nothing, works before the exploration exists and names what is left", async () => {
  expect(await planWorkflows(options())).toEqual({ workflows: null, alreadyExplored: [] });

  await openRunExploration(store, EXPLORATION_NAME);
  writePlan({ reports: { [LIST]: listReport(SEND, MERGE), [SEND.name]: findingsReport("Read twice") } });
  await exploreWorkflows(options());
  forgetStarts();

  expect(await planWorkflows(options())).toEqual({ workflows: [MERGE.name], alreadyExplored: [SEND.name] });
  expect(startedJobs()).toEqual([]);
}, TEST_TIMEOUT_MS);

function options(scope: string[] = []): ExplorePassOptions {
  const exploration = explorationPath(store, EXPLORATION_NAME);
  return { repositoryDir, factoryCommand: join(world, "factory"), workDirectory: join(world, "work"), scope, exploration };
}

function listReport(...workflows: Workflow[]): string {
  return blockReport({ workflows });
}

function findingsReport(title: string): string {
  const texts = { evidence: "Two calls.", proposed_change: "One call.", expected_gain: "Half the time.", added_complexity: "None." };
  return blockReport({ findings: [{ title, kind: "performance", area: "server", file: "server/store.ts", line: 1, rank: "high", ...texts }] });
}

function blockReport(block: object): string {
  return ["RESULT", "Done.", "ANSWERS", "```json", JSON.stringify(block), "```"].join("\n");
}

/** Sorted, since scouts run side by side. */
async function storedTitles(): Promise<string[]> {
  const findings = await readFindings(explorationPath(store, EXPLORATION_NAME));
  return findings.map(({ title }) => title).sort();
}

function writePlan(plan: FakePlan): void {
  writeFileSync(join(world, "plan.json"), JSON.stringify(plan));
}

function startedScouts(): StartedScout[] {
  const logPath = join(world, "started.jsonl");
  if (!existsSync(logPath)) return [];
  return readFileSync(logPath, "utf8").trim().split("\n").map((line) => JSON.parse(line) as StartedScout);
}

/** Lists first, then the workflows by name, since those are started side by side. */
function startedJobs(): string[] {
  const jobs = startedScouts().map(({ job }) => job);
  return [...jobs.filter((job) => job === LIST), ...jobs.filter((job) => job !== LIST).sort()];
}

function forgetStarts(): void {
  rmSync(join(world, "started.jsonl"), { force: true });
}

/** A bun script playing `factory scouts.start` and `scouts.get`; the path of the test world is baked in. */
function fakeFactorySource(): string {
  return `#!${process.execPath}
import { appendFileSync, readFileSync } from "node:fs";
import { randomUUID } from "node:crypto";
import { join } from "node:path";

const world = ${JSON.stringify(world)};
const plan = JSON.parse(readFileSync(join(world, "plan.json"), "utf8"));
const params = JSON.parse(await Bun.stdin.text());
const answer = (id, report) =>
  console.log(JSON.stringify({ result: { scout: { id, state: "done", error: null, interrupted: false, usage: null, report } } }));

if (process.argv[2] === "scouts.get") {
  const report = plan.openReports?.[params.id];
  if (report === undefined) process.exit(1);
  answer(params.id, report);
} else {
  const firstLine = params.concern.split("\\n")[0];
  const job = ${JSON.stringify([SEND.name, MERGE.name])}.find((name) => firstLine.includes(name)) ?? ${JSON.stringify(LIST)};
  appendFileSync(join(world, "started.jsonl"), JSON.stringify({ job, concern: params.concern }) + "\\n");
  answer(randomUUID(), plan.reports[job] ?? ${JSON.stringify(UNUSABLE_REPORT)});
}
`;
}
