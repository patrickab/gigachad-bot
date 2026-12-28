/**
 * Tests of ./recorded-jobs.ts on a temporary store, with a `factory` that plays scouts from a plan within the
 * test's process.
 *
 * - The n-th `scouts.start` answers the plan's n-th scout as done and logs its concern
 * - `scouts.get` answers the reports of scouts an aborted run left open; any other one fails, so that scout may still run
 * - The pass under test takes a report as the comma-separated paths it settles; "unusable" is refused, and a set
 *   `storageFault` is thrown for any report. Where an answer by a contract matters, a pass reads a list of workflows
 */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { WORKFLOW_LIST } from "agent-definitions/contracts";
import { MemoryStoreError, readAnswer } from "../../plugin-kit.ts";
import { cleanUpTestWorld, createTemporaryDirectory } from "../module-map/test-support.ts";
import { blockReport, finishedScoutReply, playFactory, typedAnswer, type FactoryCall, type FactoryReply } from "../populate/test-support.ts";
import type { ScoutJob } from "../scouting/scout-rounds.ts";
import type { ResolvedStore } from "../store.ts";
import { collectOpenJobs, runRecordedJobs } from "./recorded-jobs.ts";
import { readScoutLog, recordStartedScout } from "./records.ts";
import type { ExplorationJob, RecordedPass } from "./types.ts";

const EXPLORATION = "map/explorations/first";
const OTHER_EXPLORATION = "map/explorations/second";
const OPEN_SCOUT = "open-scout";
const UNUSABLE_REPORT = "unusable";
const REFUSAL = "the report has no block";

interface FakePlan {
  /** Answered by `scouts.start`, in start order. state: default done. */
  starts?: { id: string; report: string; answer?: unknown; state?: "done" | "running" }[];
  /** By scout id. */
  openReports?: Record<string, string>;
}

let world: string;
let store: ResolvedStore;
/** The scouts whose report was accepted, in order. */
let acceptedScouts: string[];
let storageFault: Error | null;
let scoutPlan: FakePlan;
/** In start order. */
let startedConcerns: string[];

beforeEach(() => {
  world = createTemporaryDirectory();
  const root = createTemporaryDirectory();
  store = { store: "map", root, directory: join(root, "map") };
  acceptedScouts = [];
  storageFault = null;
  scoutPlan = {};
  startedConcerns = [];
  playFactory(join(world, "factory"), startNextPlanned, answerOpenScout);
});

afterEach(cleanUpTestWorld);

test("a usable report is accepted and its scout settled", async () => {
  scoutPlan = { starts: [{ id: "scout-1", report: "f1,f2" }] };

  const outcome = await runRecordedJobs(pass(), [scoutJob("f1", "f2")]);

  expect(outcome).toMatchObject({ done: ["f1", "f2"], missed: new Map(), stillRunning: [], scoutRuns: [{ scoutId: "scout-1" }] });
  expect(await readScoutLog(store, EXPLORATION)).toEqual({
    open: [],
    settled: [{ scoutId: "scout-1", exploration: EXPLORATION, job: judgeJob("f1", "f2"), failure: null, workflows: [] }],
  });
});

test("an unusable report gets one retry that is told the reason", async () => {
  scoutPlan = { starts: [{ id: "scout-1", report: UNUSABLE_REPORT }, { id: "scout-2", report: UNUSABLE_REPORT }] };

  const outcome = await runRecordedJobs(pass(), [scoutJob("f1")]);

  expect(startedConcerns).toEqual(["f1", `f1 (f1: ${REFUSAL})`]);
  expect(outcome).toMatchObject({ done: [], missed: new Map([["f1", REFUSAL]]), stillRunning: [] });
  const { open, settled } = await readScoutLog(store, EXPLORATION);
  expect(open).toEqual([]);
  expect(settled).toMatchObject([{ scoutId: "scout-1", failure: REFUSAL }, { scoutId: "scout-2", failure: REFUSAL }]);
});

const storageFaults: [string, () => Error][] = [
  ["a store error", () => new MemoryStoreError("corrupt", "findings.jsonl: line 3 is no action")],
  ["a system error", systemError],
];

test.each(storageFaults)("%s while a report is accepted costs no retry, and a later run collects the report", async (_name, fault) => {
  storageFault = fault();
  scoutPlan = { starts: [{ id: "scout-1", report: "f1" }], openReports: { "scout-1": "f1" } };

  await expect(runRecordedJobs(pass(), [scoutJob("f1")])).rejects.toBe(storageFault);
  expect(startedConcerns).toEqual(["f1"]);

  storageFault = null;
  expect(await collectOpenJobs(pass(), ["judge"])).toMatchObject({ done: ["f1"], missed: new Map() });
});

test("the retry takes only the paths the first report missed", async () => {
  scoutPlan = { starts: [{ id: "scout-1", report: "f1" }, { id: "scout-2", report: "f2" }] };

  const outcome = await runRecordedJobs(pass(), [scoutJob("f1", "f2")]);

  expect(startedConcerns).toEqual(["f1,f2", "f2 (f2: not named)"]);
  expect(outcome).toMatchObject({ done: ["f1", "f2"], missed: new Map() });
});

test("a scout an aborted run left open is collected without a start, only for its own exploration", async () => {
  await leaveScoutOpen(EXPLORATION);
  scoutPlan = { openReports: { [OPEN_SCOUT]: "f1" } };

  const outcomeElsewhere = await collectOpenJobs(pass(OTHER_EXPLORATION), ["judge"]);
  const outcomeOfOtherKind = await collectOpenJobs(pass(), ["workflow", "workflow-list"]);
  expect([outcomeElsewhere.scoutRuns, outcomeOfOtherKind.scoutRuns, acceptedScouts]).toEqual([[], [], []]);

  expect(await collectOpenJobs(pass(), ["judge"])).toMatchObject({ done: ["f1"], missed: new Map(), stillRunning: [] });
  expect(acceptedScouts).toEqual([OPEN_SCOUT]);
  expect(startedConcerns).toEqual([]);
  expect(await readScoutLog(store, EXPLORATION)).toMatchObject({ open: [], settled: [{ scoutId: OPEN_SCOUT, failure: null }] });
});

test("a typed answer is taken, and so is the JSON block of a scout an earlier run left open", async () => {
  const workflows = [{ name: "Load", description: "Loads.", paths: ["a.ts"] }];
  const listingPass: RecordedPass = {
    ...pass(),
    accept: async (_job, given) => ({ missed: new Map(), workflows: readAnswer(WORKFLOW_LIST, given).workflows }),
  };
  await leaveScoutOpen(EXPLORATION);
  scoutPlan = { starts: [{ id: "scout-1", ...typedAnswer({ workflows }) }], openReports: { [OPEN_SCOUT]: blockReport({ workflows }) } };

  await collectOpenJobs(listingPass, ["judge"]);
  await runRecordedJobs(listingPass, [scoutJob("f2")]);

  const { open, settled } = await readScoutLog(store, EXPLORATION);
  expect(open).toEqual([]);
  expect(settled).toMatchObject([OPEN_SCOUT, "scout-1"].map((scoutId) => ({ scoutId, failure: null, workflows })));
});

test("a collected scout that may still run stays open and its paths are named", async () => {
  await leaveScoutOpen(EXPLORATION);

  const outcome = await collectOpenJobs(pass(), ["judge"]);

  expect(outcome).toMatchObject({ done: [], stillRunning: ["f1"], scoutRuns: [{ mayStillRun: true }] });
  expect([...outcome.missed.keys()]).toEqual(["f1"]);
  expect(await readScoutLog(store, EXPLORATION)).toMatchObject({ open: [{ scoutId: OPEN_SCOUT }], settled: [] });
});

test("a started scout that may still run gets no retry and stays open", async () => {
  scoutPlan = { starts: [{ id: "scout-1", report: "", state: "running" }] };

  const outcome = await runRecordedJobs(pass(), [scoutJob("f1")]);

  expect(outcome).toMatchObject({ done: [], stillRunning: ["f1"] });
  expect(startedConcerns).toHaveLength(1);
  expect(await readScoutLog(store, EXPLORATION)).toMatchObject({ open: [{ scoutId: "scout-1" }], settled: [] });
});

test("a start joined to a recorded scout is not recorded twice", async () => {
  await leaveScoutOpen(EXPLORATION);
  scoutPlan = { starts: [{ id: OPEN_SCOUT, report: "f1" }] };

  expect(await runRecordedJobs(pass(), [scoutJob("f1")])).toMatchObject({ done: ["f1"] });

  const { open, settled } = await readScoutLog(store, EXPLORATION);
  expect([open.length, settled.length]).toEqual([0, 1]);
});

test("a start joined to a scout of another exploration leaves it open there", async () => {
  await leaveScoutOpen(OTHER_EXPLORATION);
  scoutPlan = { starts: [{ id: OPEN_SCOUT, report: "f1" }] };

  expect(await runRecordedJobs(pass(), [scoutJob("f1")])).toMatchObject({ done: ["f1"] });

  expect((await readScoutLog(store, OTHER_EXPLORATION)).open).toMatchObject([{ scoutId: OPEN_SCOUT }]);
});

function pass(exploration = EXPLORATION): RecordedPass {
  return {
    repositoryDir: world,
    factoryCommand: join(world, "factory"),
    store,
    exploration,
    prepare: async (paths, _deliveryDirectory, refusedBefore) => {
      const reasons = [...refusedBefore].map(([path, reason]) => ` (${path}: ${reason})`);
      return { concern: paths.join(",") + reasons.join("") };
    },
    jobOf: (paths) => judgeJob(...paths),
    accept: async (job, { report }, scoutId) => {
      if (storageFault !== null) throw storageFault;
      if (report === UNUSABLE_REPORT) throw new Error(REFUSAL);
      acceptedScouts.push(scoutId);
      const settledIds = report.split(",");
      const findingIds = job.kind === "judge" ? job.findingIds : [];
      const missedIds = findingIds.filter((id) => !settledIds.includes(id));
      return { missed: new Map(missedIds.map((id) => [id, "not named"])), workflows: [] };
    },
  };
}

/** As the file system throws it. */
function systemError(): Error {
  try {
    readFileSync(join(world, "missing"));
  } catch (error) {
    return error as Error;
  }
  throw new Error("the read of a missing file did not fail");
}

const judgeJob = (...findingIds: string[]): ExplorationJob => ({ kind: "judge", findingIds });
const scoutJob = (...paths: string[]): ScoutJob => ({ paths, deliveryDirectory: join(world, "delivery") });

const leaveScoutOpen = (exploration: string): Promise<void> =>
  recordStartedScout(store, { scoutId: OPEN_SCOUT, exploration, job: judgeJob("f1") });

async function startNextPlanned({ params }: FactoryCall): Promise<FactoryReply> {
  const scout = scoutPlan.starts?.[startedConcerns.length];
  startedConcerns.push(params.task);
  if (scout === undefined) throw new Error("the plan has no further scout");
  return finishedScoutReply(scout);
}

async function answerOpenScout(scoutId: string): Promise<FactoryReply> {
  const report = scoutPlan.openReports?.[scoutId];
  if (report === undefined) throw new Error(`scout ${scoutId} is not known`);
  return finishedScoutReply({ id: scoutId, report });
}
