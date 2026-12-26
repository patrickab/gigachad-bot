/**
 * Tests of ./workflow-pass.ts on a temporary git repository and store, with a `factory` that plays
 * the scouts within the test's process.
 *
 * - `scouts.start` answers the planned report of the workflow the concern's first line names, else the planned list
 * - `scouts.get` answers the reports of scouts an aborted run left open; any other one fails, so that scout may still run
 */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { join } from "node:path";
import { readFindings } from "memory-store/exploration";
import { cleanUpTestWorld, createCommittedRepository, createTemporaryDirectory } from "../module-map/test-support.ts";
import { blockReport, finishedScoutReply, playFactory, type FactoryCall, type FactoryReply } from "../populate/test-support.ts";
import { resolveStore, type ResolvedStore } from "../store.ts";
import { explorationPath, openRunExploration } from "./findings.ts";
import { recordStartedScout } from "./records.ts";
import type { ExplorePassOptions, Workflow } from "./types.ts";
import { workflowPass } from "./workflow-pass.ts";

const { run: exploreWorkflows, plan: planWorkflows } = workflowPass;

const TEST_TIMEOUT_MS = 60_000;
const EXPLORATION_NAME = "first";
const OPEN_SCOUT = "open-scout";
const LIST = "list";
const UNUSABLE_REPORT = "no block";
const SEND: Workflow = { name: "Send a message", description: "From the box to the store.", paths: ["web/box.ts", "server/store.ts"] };
const MERGE: Workflow = { name: "Merge a wave", description: "From the command to git.", paths: ["cli/merge.ts"] };
const REPOSITORY_FILES = Object.fromEntries([...SEND.paths, ...MERGE.paths].map((path) => [path, "export const value = 1;\n"]));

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
let scoutPlan: FakePlan;
/** In start order. */
let startedScouts: StartedScout[];

beforeEach(async () => {
  world = createTemporaryDirectory();
  process.env.MEMORY_STORE_ROOT = createTemporaryDirectory();
  scoutPlan = { reports: {} };
  startedScouts = [];
  playFactory(join(world, "factory"), exploreByPlan, answerOpenScout);

  repositoryDir = createCommittedRepository(REPOSITORY_FILES).repositoryDir;
  store = await resolveStore(repositoryDir);
});

afterEach(() => {
  if (savedStoreRoot === undefined) delete process.env.MEMORY_STORE_ROOT;
  else process.env.MEMORY_STORE_ROOT = savedStoreRoot;
  cleanUpTestWorld();
});

test("each listed workflow gets one scout, its findings are stored, and a second run starts none", async () => {
  await openRunExploration(store, EXPLORATION_NAME);
  scoutPlan = { reports: { [LIST]: listReport(SEND, MERGE), [SEND.name]: findingsReport("Read twice"), [MERGE.name]: findingsReport("Built twice") } };

  const outcome = await exploreWorkflows(options());

  expect(outcome).toMatchObject({ listFailure: null, explored: [SEND.name, MERGE.name], alreadyExplored: [], unexplored: [], findingCount: 2 });
  expect(startedJobs()).toEqual([LIST, MERGE.name, SEND.name]);
  expect(await storedTitles()).toEqual(["Built twice", "Read twice"]);

  startedScouts = [];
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
  scoutPlan = { reports: { [LIST]: listReport(SEND, MERGE), [SEND.name]: findingsReport("Read twice") } };
  const failedOutcome = await exploreWorkflows(options());
  expect(failedOutcome).toMatchObject({ explored: [SEND.name], unexplored: [{ name: MERGE.name, reason: expect.stringContaining("json block") }] });

  startedScouts = [];
  scoutPlan = { reports: { [MERGE.name]: findingsReport("Built twice") } };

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
  scoutPlan = { reports: { [LIST]: report } };

  const { listFailure, ...outcome } = await exploreWorkflows(options(scope));

  expect(listFailure).toContain(reason);
  expect(outcome).toMatchObject({ explored: [], unexplored: [] });
  expect(startedJobs()).toEqual([LIST, LIST]);
  expect(startedScouts[1].concern).toContain(listFailure!);
}, TEST_TIMEOUT_MS);

test("another scope gets a list of its own, told what is explored already", async () => {
  await openRunExploration(store, EXPLORATION_NAME);
  scoutPlan = { reports: { [LIST]: listReport(SEND), [SEND.name]: findingsReport("Read twice") } };
  await exploreWorkflows(options(["web", "server"]));
  await exploreWorkflows(options(["server", "web"]));
  expect(startedJobs()).toEqual([LIST, SEND.name]);

  startedScouts = [];
  scoutPlan = { reports: { [LIST]: listReport(MERGE), [MERGE.name]: findingsReport("Built twice") } };

  expect(await exploreWorkflows(options(["cli"]))).toMatchObject({ explored: [MERGE.name], alreadyExplored: [SEND.name] });
  expect(startedScouts[0].concern).toContain(SEND.name);
}, TEST_TIMEOUT_MS);

test("scouts an aborted run left open are collected, and one that may still run gets no second scout", async () => {
  const exploration = await openRunExploration(store, EXPLORATION_NAME);
  await recordStartedScout(store, { scoutId: "open-list", exploration, job: { kind: "workflow-list", scope: [] } });
  await recordStartedScout(store, { scoutId: OPEN_SCOUT, exploration, job: { kind: "workflow", workflow: SEND } });
  await recordStartedScout(store, { scoutId: "running-scout", exploration, job: { kind: "workflow", workflow: MERGE } });
  scoutPlan = { reports: {}, openReports: { "open-list": listReport(SEND, MERGE), [OPEN_SCOUT]: findingsReport("Read twice") } };

  const outcome = await exploreWorkflows(options());

  expect(outcome).toMatchObject({ listFailure: null, explored: [SEND.name], unexplored: [{ name: MERGE.name }], findingCount: 1 });
  expect(startedJobs()).toEqual([]);
  expect(await storedTitles()).toEqual(["Read twice"]);
}, TEST_TIMEOUT_MS);

test("while a scout may still list the workflows no second one is started", async () => {
  const exploration = await openRunExploration(store, EXPLORATION_NAME);
  await recordStartedScout(store, { scoutId: OPEN_SCOUT, exploration, job: { kind: "workflow-list", scope: [] } });
  scoutPlan = { reports: { [LIST]: listReport(SEND) } };

  expect(await exploreWorkflows(options())).toMatchObject({ listFailure: expect.stringContaining("may still run"), explored: [] });
  expect(startedJobs()).toEqual([]);
}, TEST_TIMEOUT_MS);

test("the plan starts nothing, works before the exploration exists and names what is left", async () => {
  expect(await planWorkflows(options())).toEqual({ workflows: null, alreadyExplored: [] });

  await openRunExploration(store, EXPLORATION_NAME);
  scoutPlan = { reports: { [LIST]: listReport(SEND, MERGE), [SEND.name]: findingsReport("Read twice") } };
  await exploreWorkflows(options());
  startedScouts = [];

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

/** Sorted, since scouts run side by side. */
async function storedTitles(): Promise<string[]> {
  const findings = await readFindings(explorationPath(store, EXPLORATION_NAME));
  return findings.map(({ title }) => title).sort();
}

/** Lists first, then the workflows by name, since those are started side by side. */
function startedJobs(): string[] {
  const jobs = startedScouts.map(({ job }) => job);
  return [...jobs.filter((job) => job === LIST), ...jobs.filter((job) => job !== LIST).sort()];
}

async function exploreByPlan({ params }: FactoryCall): Promise<FactoryReply> {
  const { concern } = params;
  const firstLine = concern.split("\n")[0]!;
  const job = [SEND.name, MERGE.name].find((name) => firstLine.includes(name)) ?? LIST;
  startedScouts.push({ job, concern });
  return finishedScoutReply({ report: scoutPlan.reports[job] ?? UNUSABLE_REPORT });
}

async function answerOpenScout(scoutId: string): Promise<FactoryReply> {
  const report = scoutPlan.openReports?.[scoutId];
  if (report === undefined) throw new Error(`scout ${scoutId} is not known`);
  return finishedScoutReply({ id: scoutId, report });
}
