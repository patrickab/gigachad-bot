/**
 * Tests of ./scout-rounds.ts with a fake factory command and a pass that touches no repository.
 *
 * - The fake factory answers a scout's calls from a script of the test: `scouts.start` the first entry, each
 *   `scouts.get` the next one, the last one repeated; a scout's id is its task
 * - It answers `actions` with the test's listing of `scouts.start`, or fails it without one; such a call is no scout's call
 * - The factory's calls and the pass's hooks write into one event log, so a test can compare their order
 * - The scout's hour is over by moving this process's clock, never by waiting
 */
import { afterEach, beforeEach, describe, expect, setSystemTime, test } from "bun:test";
import { appendFileSync, chmodSync, existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { WORKFLOW_LIST } from "agent-definitions/contracts";
import { jsonBlockRules } from "../../plugin-kit.ts";
import { awaitScout, runScoutJobs, SCOUT_TIME_LIMIT_MS, type ScoutPass, type ScoutRequest } from "./scout-rounds.ts";
import type { ScoutRun } from "./types.ts";

const SCOUT_ID = "scout-1";
const RUNNING = { state: "running" };
const DONE = { state: "done", report: "the whole report", usage: { cost: 0.25 } };
const DONE_RUN: ScoutRun = { scoutId: SCOUT_ID, failure: null, costDollars: 0.25, report: "the whole report", answer: null, mayStillRun: false };
const LISTING_WITH_ANSWER = { params: { properties: { type: {}, task: {}, answer: {} } } };
const LISTING_WITHOUT_ANSWER = { params: { properties: { type: {}, task: {} } } };

/** `errorCode`: the factory answers this error instead of a scout. */
type ScriptedAnswer = { state: string; report?: string; answer?: unknown; usage?: { cost: number } } | { errorCode: string };

interface FactoryCall {
  argv: string[];
  /** Null for a listing. */
  params: Record<string, unknown> | null;
}

let world: string;
let eventLogPath: string;
let callLogPath: string;
let fakeFactoryPath: string;

beforeEach(() => {
  world = mkdtempSync(join(tmpdir(), "scout-rounds-test-"));
  eventLogPath = join(world, "events.log");
  callLogPath = join(world, "calls.jsonl");
  fakeFactoryPath = join(world, "fake-factory");
});

afterEach(() => {
  setSystemTime();
  rmSync(world, { recursive: true, force: true });
});

describe("runScoutJobs", () => {
  test("a scout still running after one wait is awaited again and its report reaches missedOf", async () => {
    writeFakeFactory([RUNNING, RUNNING, DONE]);
    const pass = createPass({ request: { concern: SCOUT_ID, length: "full" } });

    const [outcome] = await runScoutJobs(pass, [createJob()]);

    expect(pass.checkedRuns).toEqual([DONE_RUN]);
    expect(outcome).toEqual({ written: ["a.ts"], missed: [], scoutRuns: [DONE_RUN] });
    const waitCall = { argv: ["scouts.get", "-", "--call"], params: { id: SCOUT_ID, wait: true } };
    expect(factoryCalls()).toEqual([
      { argv: ["scouts.start", "-", "--call"], params: { type: "scout", task: SCOUT_ID, params: { repo: world, length: "full" } } },
      waitCall,
      waitCall,
    ]);
  });

  test.each<[string, ScoutRequest, Record<string, unknown>]>([
    [
      "a scout with writes and length",
      { concern: SCOUT_ID, writes: ["src"], length: "full" },
      { type: "scout", params: { length: "full", writes: ["src"] } },
    ],
    ["an explainer, which takes neither", { concern: SCOUT_ID, role: "explainer" }, { type: "explainer", params: {} }],
  ])("%s is started by its type and that type's params", async (_, request, expected) => {
    writeFakeFactory([DONE]);

    await runScoutJobs(createPass({ request }), [createJob()]);

    const params = { ...(expected.params as object), repo: world };
    expect(factoryCalls().map((call) => call.params)).toEqual([{ type: expected.type, task: SCOUT_ID, params }]);
  });

  test("a request with a contract names it to a factory that takes one and brings the value back", async () => {
    const answer = { workflows: [] };
    writeFakeFactory([{ ...DONE, answer }], LISTING_WITH_ANSWER);
    const pass = createPass({ request: { concern: SCOUT_ID, answer: WORKFLOW_LIST }, missed: ["a.ts"] });

    await runScoutJobs(pass, [createJob()]);

    const start = { argv: ["scouts.start", "-", "--call"], params: { type: "scout", task: SCOUT_ID, answer: WORKFLOW_LIST.name, params: { repo: world, length: "brief" } } };
    expect(factoryCalls()).toEqual([{ argv: ["actions", "scouts.start", "--json"], params: null }, start, start]);
    expect(pass.checkedRuns).toEqual([{ ...DONE_RUN, answer }, { ...DONE_RUN, answer }]);
  });

  test.each<[string, object | null]>([
    ["does not list the answer", LISTING_WITHOUT_ANSWER],
    ["fails to list its actions", null],
  ])("a factory that %s is asked for a JSON block instead", async (_, listing) => {
    writeFakeFactory([DONE], listing);

    await runScoutJobs(createPass({ request: { concern: SCOUT_ID, answer: WORKFLOW_LIST } }), [createJob()]);

    const [, start] = factoryCalls();
    expect(start!.params).toEqual({
      type: "scout",
      task: [SCOUT_ID, ...jsonBlockRules(WORKFLOW_LIST)].join("\n"),
      params: { repo: world, length: "brief" },
    });
  });

  test("the started hook has ended before the first wait", async () => {
    writeFakeFactory([RUNNING, DONE]);
    const pass = createPass({
      started: async (scoutId, paths) => {
        await Bun.sleep(50);
        logEvent(`started ${scoutId} ${paths.join()}`);
      },
    });

    await runScoutJobs(pass, [createJob()]);

    expect(events()).toEqual(["scouts.start", `started ${SCOUT_ID} a.ts`, "scouts.get"]);
  });

  test("a start answer in a final state needs no wait", async () => {
    writeFakeFactory([DONE]);
    const pass = createPass({});

    await runScoutJobs(pass, [createJob()]);

    expect(pass.checkedRuns).toEqual([DONE_RUN]);
    expect(events()).toEqual(["scouts.start"]);
  });

  test("a scout over the time limit is a failure, checked once and not retried", async () => {
    writeFakeFactory([RUNNING]);
    const pass = createPass({
      missed: ["a.ts"],
      started: async () => void setSystemTime(Date.now() + SCOUT_TIME_LIMIT_MS),
    });

    const [outcome] = await runScoutJobs(pass, [createJob()]);

    const timedOutRun = { scoutId: SCOUT_ID, failure: `scout ${SCOUT_ID} timed out`, costDollars: null, report: null, answer: null, mayStillRun: true };
    expect(outcome).toEqual({ written: [], missed: ["a.ts"], scoutRuns: [timedOutRun] });
    expect(pass.checkedRuns).toEqual([timedOutRun]);
  });

  test("a scout whose wait fails gets no retry, since it may still run", async () => {
    writeFakeFactory([RUNNING, { errorCode: "internal" }]);
    const pass = createPass({ missed: ["a.ts"] });

    const [outcome] = await runScoutJobs(pass, [createJob()]);

    expect(outcome.missed).toEqual(["a.ts"]);
    expect(outcome.scoutRuns).toEqual([{ scoutId: SCOUT_ID, failure: expect.any(String), costDollars: null, report: null, answer: null, mayStillRun: true }]);
  });

  test("a scout the factory no longer knows has ended, so its job is retried", async () => {
    writeFakeFactory([RUNNING, { errorCode: "not_found" }, DONE]);
    const pass = createPass({ missed: ["a.ts"] });

    const [outcome] = await runScoutJobs(pass, [createJob()]);

    const removedRun = { scoutId: SCOUT_ID, failure: expect.any(String), costDollars: null, report: null, answer: null, mayStillRun: false };
    expect(outcome.scoutRuns).toEqual([removedRun, DONE_RUN]);
  });
});

test("awaitScout answers the run of a scout started earlier", async () => {
  // the first entry is the start's answer, which an earlier run got
  writeFakeFactory([RUNNING, RUNNING, DONE]);
  logEvent("scouts.start");

  expect(await awaitScout(fakeFactoryPath, SCOUT_ID)).toEqual(DONE_RUN);
  expect(events()).toEqual(["scouts.start", "scouts.get", "scouts.get"]);
});

interface PassBehaviour {
  request?: ScoutRequest;
  /** What missedOf answers for every run. */
  missed?: string[];
  started?: ScoutPass["started"];
}

/** A pass that keeps the runs its missedOf was called with. */
function createPass({ request = { concern: SCOUT_ID }, missed = [], started }: PassBehaviour): ScoutPass & { checkedRuns: ScoutRun[] } {
  const checkedRuns: ScoutRun[] = [];
  return {
    repositoryDir: world,
    factoryCommand: fakeFactoryPath,
    prepare: async () => request,
    started,
    missedOf: async (_, run) => {
      checkedRuns.push(run);
      return missed;
    },
    checkedRuns,
  };
}

function createJob() {
  return { paths: ["a.ts"], deliveryDirectory: join(world, "delivery") };
}

function logEvent(event: string): void {
  appendFileSync(eventLogPath, `${event}\n`);
}

function events(): string[] {
  return loggedLines(eventLogPath);
}

function factoryCalls(): FactoryCall[] {
  return loggedLines(callLogPath).map((line) => JSON.parse(line) as FactoryCall);
}

function loggedLines(path: string): string[] {
  return existsSync(path) ? readFileSync(path, "utf8").trim().split("\n") : [];
}

/** A bun script answering its n-th scout's call with the n-th of `answers`, counted in the event log. */
function writeFakeFactory(answers: ScriptedAnswer[], listing: object | null = null): void {
  const script = `#!${process.execPath}
import { appendFileSync, readFileSync } from "node:fs";

const answers = ${JSON.stringify(answers)};
const argv = process.argv.slice(2);
const isListing = argv[0] === "actions";
const params = isListing ? null : JSON.parse(await Bun.stdin.text());
appendFileSync(${JSON.stringify(eventLogPath)}, argv[0] + "\\n");
appendFileSync(${JSON.stringify(callLogPath)}, JSON.stringify({ argv, params }) + "\\n");
if (isListing) {
  const listing = ${JSON.stringify(listing)};
  if (listing === null) process.exit(1);
  console.log(JSON.stringify(listing));
  process.exit(0);
}

const events = readFileSync(${JSON.stringify(eventLogPath)}, "utf8").split("\\n");
const callCount = events.filter((event) => event.startsWith("scouts.")).length;
const answer = answers[Math.min(callCount, answers.length) - 1];
if (answer.errorCode !== undefined) {
  console.log(JSON.stringify({ error: { code: answer.errorCode, message: "fake failure", detail: null } }));
  process.exit(1);
}
const scout = { id: params.id ?? params.task, error: null, interrupted: false, usage: null, report: null, ...answer };
console.log(JSON.stringify({ result: { scout } }));
`;
  writeFileSync(fakeFactoryPath, script);
  chmodSync(fakeFactoryPath, 0o755);
}
