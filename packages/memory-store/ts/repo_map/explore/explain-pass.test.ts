/**
 * Tests of ./explain-pass.ts on a temporary repository and store, with a `factory` that plays explainers within the test's
 * process.
 *
 * - The fake factory answers a `scouts.start` with the plan's outcomes, as a typed answer, on the findings the request
 *   opens with: `first` for a finding no explainer was started for before, else `retry`; a finding without an entry is
 *   left out of the answer
 * - An explainer of the finding `answersAfterDuplicate` answers only once the store holds a duplicate, which fixes the
 *   order of two explainers of one round
 * - `scouts.get` answers the explainers an aborted run left open, with a JSON block as their report; any other one fails,
 *   so that scout may still run
 */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import {
  addFindings, applyExplainerReport, readFindings, type Finding, type FindingOutcome, type FindingProposal,
} from "memory-store/exploration";
import { cleanUpTestWorld, createCommittedRepository, createTemporaryDirectory, git } from "../module-map/test-support.ts";
import { blockReport, finishedScoutReply, playFactory, typedAnswer, type FactoryCall, type FactoryReply } from "../populate/test-support.ts";
import { resolveStore, type ResolvedStore } from "../store.ts";
import { explainPass } from "./explain-pass.ts";
import { explorationPath, openRunExploration } from "./findings.ts";
import { readScoutLog, recordStartedScout } from "./records.ts";
import type { ExplorePassOptions } from "./types.ts";

const { run: explainFindings, plan: planExplanation } = explainPass;

const OPEN_SCOUT = "open-scout";
const COMMIT = "abc1234";
/** A medium finding is rated without an explanation. */
const CONFIRMED = { outcome: "real", reason: "seen in the source", impact: "medium", gain: "medium", complexity: "small" } as const;
const REJECTED = { outcome: "not-real", reason: "a caller guards it" } as const;
const EXPLANATION = {
  problem: "Saving stops.", impact: "Every user.", recommended: 0, recommendation: "It is small.",
  solutions: [{ title: "Free the lock", description: "Also after an error.", effort: "small" as const }],
};

const PROPOSAL: FindingProposal = {
  title: "Lock leaks", category: "structure", impact: "high", area: "src/store", problem: "no `finally`",
  evidence: [{ file: "src/store/lock.ts", line: 1 }], boundary: [],
};
const shownIn = (file: string): Partial<FindingProposal> => ({ evidence: [{ file, line: 1 }] });
const duplicateOf = (original: string) => ({ outcome: "duplicate", reason: "the same lock", duplicate_of: original }) as const;

type Outcome = Record<string, unknown>;

interface FakePlan {
  /** By finding id; a list puts several outcomes on the finding into the report. */
  first?: Record<string, Outcome | Outcome[]>;
  retry?: Record<string, Outcome | Outcome[]>;
  answersAfterDuplicate?: string;
  /** By scout id. */
  openReports?: Record<string, string>;
}

interface StartedExplainer {
  findingIds: string[];
  concern: string;
  type: string;
  answer?: string;
}

const savedStoreRoot = process.env.MEMORY_STORE_ROOT;
let world: string;
let repositoryDir: string;
let store: ResolvedStore;
let exploration: string;
let scoutPlan: FakePlan;
/** In start order. */
let startedExplainers: StartedExplainer[];

beforeEach(async () => {
  world = createTemporaryDirectory();
  process.env.MEMORY_STORE_ROOT = createTemporaryDirectory();
  scoutPlan = {};
  startedExplainers = [];
  repositoryDir = createCommittedRepository({ "src/store/lock.ts": "export const lock = 1;\n" }).repositoryDir;
  store = await resolveStore(repositoryDir);
  exploration = await openRunExploration(store, "first");
  playFactory(join(world, "factory"), explainByPlan, answerOpenScout);
});

afterEach(() => {
  if (savedStoreRoot === undefined) delete process.env.MEMORY_STORE_ROOT;
  else process.env.MEMORY_STORE_ROOT = savedStoreRoot;
  cleanUpTestWorld();
});

describe("explainFindings", () => {
  test("outcomes set status, impact, resolution and the link of a duplicate", async () => {
    // A merged duplicate hands its impact on, and a high original would need an explanation
    const [confirmed, rejected, duplicate, closed] = await propose({}, {}, { impact: "medium" }, {});
    const notWorth = { outcome: "not-worth", reason: "nobody would notice" };
    scoutPlan = { first: { [confirmed]: CONFIRMED, [rejected]: REJECTED, [duplicate]: duplicateOf(confirmed), [closed]: notWorth } };

    const outcome = await explainFindings(options());

    expect(outcome).toMatchObject({ confirmed: [confirmed], rejected: [rejected], duplicates: [duplicate], closed: [closed], unchecked: [] });
    expect(outcome.scoutRuns).toHaveLength(1);
    expect(await storedFindings()).toMatchObject([
      { id: confirmed, status: "confirmed", status_reason: CONFIRMED.reason },
      { id: rejected, status: "rejected", status_reason: REJECTED.reason },
      { id: duplicate, status: "duplicate", duplicate_of: confirmed },
      { id: closed, resolution: "dropped", closed_by: "explainer" },
    ]);
  });

  test("asks for scouts of role explainer with the brief of the current commit; only critical and high ones are explained", async () => {
    const [high, medium] = await propose({}, {});
    const rated = { ...CONFIRMED, impact: "high", gain: "high", explanation: EXPLANATION };
    scoutPlan = { first: { [high]: rated, [medium]: { ...CONFIRMED, explanation: EXPLANATION } } };

    await explainFindings(options());

    const head = git(repositoryDir, "rev-parse", "HEAD").trim();
    expect(startedExplainers).toMatchObject([{ type: "explainer", answer: "finding_outcomes", concern: expect.stringContaining(head) }]);
    expect(await storedFindings()).toMatchObject([
      { impact: "high", explanation: EXPLANATION },
      { impact: "medium", explanation: null },
    ]);
  });

  const faults: [string, Outcome | Outcome[], string][] = [
    ["left out", [], "no outcome"],
    ["named twice", [CONFIRMED, REJECTED], "more than once"],
    ["a duplicate of an unknown finding", duplicateOf("finding-99"), "finding-99"],
    ["high without an explanation", { ...CONFIRMED, impact: "high" }, "explanation"],
  ];
  test.each(faults)("a finding %s alone gets one retry and is then unchecked", async (_case, outcomes, reason) => {
    const [sound, faulty] = await propose({}, {});
    scoutPlan = { first: { [sound]: CONFIRMED, [faulty]: outcomes }, retry: { [faulty]: outcomes } };

    const outcome = await explainFindings(options());

    expect(outcome).toMatchObject({ confirmed: [sound], unchecked: [{ name: faulty }] });
    const [{ reason: uncheckedReason }] = outcome.unchecked;
    expect(uncheckedReason).toContain(reason);
    expect(startedExplainers.map(({ findingIds }) => findingIds)).toEqual([[sound, faulty], [faulty]]);
    expect(startedExplainers[1].concern).toContain(uncheckedReason);
    expect(await storedFindings()).toMatchObject([{ status: "confirmed" }, { status: "proposed" }]);
  });

  test("an answer with a fault in its form settles nothing, and the retry does", async () => {
    const [first, second] = await propose({}, {});
    scoutPlan = { first: { [first]: REJECTED, [second]: { ...CONFIRMED, impact: "low" } }, retry: { [first]: CONFIRMED, [second]: CONFIRMED } };

    expect(await explainFindings(options())).toMatchObject({ confirmed: [first, second], rejected: [], unchecked: [] });
  });

  test("a duplicate of a finding the store or the same report rejects is checked on its own by the retry", async () => {
    const [rejectedBefore, rejectedNow, ofStored, ofReported] = await propose({}, {}, {}, {});
    await settleEarlier({ id: rejectedBefore, ...REJECTED });
    scoutPlan = {
      first: { [rejectedNow]: REJECTED, [ofStored]: duplicateOf(rejectedBefore), [ofReported]: duplicateOf(rejectedNow) },
      retry: { [ofStored]: CONFIRMED, [ofReported]: CONFIRMED },
    };

    expect(await explainFindings(options())).toMatchObject({ confirmed: [ofStored, ofReported], rejected: [rejectedNow], duplicates: [], unchecked: [] });
    expect(startedExplainers.map(({ findingIds }) => findingIds)).toEqual([[rejectedNow, ofStored, ofReported], [ofStored, ofReported]]);
  });

  describe("a duplicate whose original another explainer of the run rejects afterwards", () => {
    let duplicate: string;
    let original: string;
    let plan: FakePlan;

    beforeEach(async () => {
      const fillers = await propose(...Array.from({ length: 9 }, () => ({ area: "src/a" })));
      [duplicate, original] = await propose({ area: "src/a" }, { area: "src/b" });
      const fillerOutcomes = Object.fromEntries(fillers.map((id) => [id, CONFIRMED]));
      plan = { first: { ...fillerOutcomes, [duplicate]: duplicateOf(original), [original]: REJECTED }, answersAfterDuplicate: original };
    });

    test("gets an outcome of its own", async () => {
      scoutPlan = { ...plan, retry: { [duplicate]: CONFIRMED } };

      const outcome = await explainFindings(options());

      expect(outcome).toMatchObject({ confirmed: expect.arrayContaining([duplicate]), rejected: [original], duplicates: [], unchecked: [] });
      expect(outcome.scoutRuns).toHaveLength(3);
      expect(startedExplainers[2].findingIds).toEqual([duplicate]);
    });

    test("is unchecked when its new explainers give no outcome, and the run ends", async () => {
      scoutPlan = plan;

      const outcome = await explainFindings(options());

      expect(outcome).toMatchObject({ rejected: [original], duplicates: [], unchecked: [{ name: duplicate, reason: expect.stringContaining("no outcome") }] });
      expect(startedExplainers.slice(2).map(({ findingIds }) => findingIds)).toEqual([[duplicate], [duplicate]]);
    });
  });

  test("a duplicate an earlier run left without its original is due, and its rejection makes its own duplicate due", async () => {
    const [rejected, duplicate, ofDuplicate] = await propose({}, {}, {});
    await settleEarlier({ id: ofDuplicate, ...duplicateOf(duplicate) });
    await settleEarlier({ id: duplicate, ...duplicateOf(rejected) });
    await settleEarlier({ id: rejected, ...REJECTED });
    scoutPlan = { first: { [duplicate]: REJECTED, [ofDuplicate]: CONFIRMED } };

    expect(await planExplanation(options())).toEqual({ groups: [[duplicate]] });
    expect(await explainFindings(options())).toMatchObject({ confirmed: [ofDuplicate], rejected: [duplicate], duplicates: [], unchecked: [] });
    expect(startedExplainers.map(({ findingIds }) => findingIds)).toEqual([[duplicate], [ofDuplicate]]);
  });

  test("an explainer confirms no finding outside its group", async () => {
    const [own, foreign] = await propose({}, shownIn("docs/a.md"));
    scoutPlan = { first: { [own]: [CONFIRMED, { ...CONFIRMED, id: foreign }] } };

    expect(await explainFindings(options({ scope: ["src"] }))).toMatchObject({ confirmed: [own], unchecked: [] });
    expect(await storedFindings()).toMatchObject([{ status: "confirmed" }, { status: "proposed" }]);
  });

  test("settled findings and those outside the scope are given to no explainer", async () => {
    // One shown by a command alone lies where its area does
    const byCommand = { evidence: [{ command: "ls *.lock", output: "a.lock" }] };
    const [settled, outside, open] = await propose({}, shownIn("src/storefront.ts"), byCommand);
    await settleEarlier({ id: settled, ...REJECTED });
    scoutPlan = { first: { [open]: CONFIRMED } };

    const outcome = await explainFindings(options({ scope: ["src/store"] }));

    expect(outcome).toMatchObject({ confirmed: [open], rejected: [], unchecked: [] });
    expect(startedExplainers.map(({ findingIds }) => findingIds)).toEqual([[open]]);
    expect((await storedFindings()).find(({ id }) => id === outside)?.status).toBe("proposed");
  });

  test("an explainer an aborted run left open settles its findings, and only those it missed get a new one", async () => {
    const [settledBefore, missed] = await propose({}, {});
    const job = { kind: "explain" as const, findingIds: [settledBefore, missed], commit: COMMIT };
    await recordStartedScout(store, { scoutId: OPEN_SCOUT, exploration, job });
    // The aborted run had applied the report and not yet settled the scout
    await settleEarlier({ id: settledBefore, ...REJECTED });
    scoutPlan = { first: { [missed]: CONFIRMED }, openReports: { [OPEN_SCOUT]: reportOf([{ id: settledBefore, ...REJECTED }]) } };

    expect(await explainFindings(options())).toMatchObject({ confirmed: [missed], unchecked: [] });

    expect(startedExplainers).toMatchObject([{ findingIds: [missed], concern: expect.stringContaining("no outcome") }]);
    expect((await readScoutLog(store, exploration)).open).toEqual([]);
  });

  test("a finding whose explainer may still run gets no other one and is unchecked", async () => {
    const [held, free] = await propose({}, {});
    await recordStartedScout(store, { scoutId: OPEN_SCOUT, exploration, job: { kind: "explain", findingIds: [held], commit: COMMIT } });
    scoutPlan = { first: { [free]: CONFIRMED } };

    expect(await explainFindings(options())).toMatchObject({ confirmed: [free], unchecked: [{ name: held }] });
    expect(startedExplainers.map(({ findingIds }) => findingIds)).toEqual([[free]]);
  });

  test("a stored judge job is not collected, so its findings are explained", async () => {
    const [judged] = await propose({});
    await recordStartedScout(store, { scoutId: OPEN_SCOUT, exploration, job: { kind: "judge", findingIds: [judged] } });
    scoutPlan = { first: { [judged]: CONFIRMED } };

    expect(await explainFindings(options())).toMatchObject({ confirmed: [judged], unchecked: [] });
  });
});

describe("planExplanation", () => {
  test("small neighbouring areas share an explainer up to ten findings, and nothing is started", async () => {
    const proposeInArea = (area: string, count: number) => propose(...Array.from({ length: count }, () => ({ area })));
    const routes = await proposeInArea("src/routes", 2);
    const editor = await proposeInArea("src/editor", 9);
    const chats = await proposeInArea("src/chats", 3);
    const agents = await proposeInArea("src/agents", 7);

    const { groups } = await planExplanation(options());

    expect(groups).toEqual([[...agents, ...chats], editor, routes]);
    expect(startedExplainers).toEqual([]);
    expect((await storedFindings()).every(({ status }) => status === "proposed")).toBe(true);
  });

  test("an area with more than ten findings is divided, one boundary's findings together", async () => {
    const boundary = ["src/store", "src/routes"];
    const storeIds = await propose({ boundary }, ...Array.from({ length: 10 }, () => ({})), { boundary: [...boundary].reverse() });
    const [otherArea] = await propose({ area: "src/chats" });
    const [firstOfBoundary, lastOfBoundary] = [storeIds[0], storeIds[11]];

    const { groups } = await planExplanation(options());

    expect(groups).toEqual([[otherArea], storeIds.slice(1, 11), [firstOfBoundary, lastOfBoundary]]);
  });

  test("an exploration not started yet has nothing to explain and stays unstarted", async () => {
    const unstarted = explorationPath(store, "second");
    expect(await planExplanation(options({ exploration: unstarted }))).toEqual({ groups: [] });
    await expect(readFindings(unstarted, { root: store.root })).rejects.toMatchObject({ code: "not_found" });
  });
});

function options(changes: Partial<ExplorePassOptions> = {}): ExplorePassOptions {
  return { repositoryDir, factoryCommand: join(world, "factory"), workDirectory: join(world, "work"), scope: [], exploration, ...changes };
}

let proposalCount = 0;

/** Adds one finding per entry, told apart by its title; their ids. */
async function propose(...changes: Partial<FindingProposal>[]): Promise<string[]> {
  const proposals = changes.map((change) => ({ ...PROPOSAL, title: `Lock leaks ${++proposalCount}`, ...change }));
  const added = await addFindings(exploration, proposals, "finder", { root: store.root });
  return added.map(({ id }) => id);
}

/** Applies one outcome as an explainer of an earlier run did. */
async function settleEarlier(outcome: FindingOutcome): Promise<void> {
  const run = { exploration, kind: "explain" as const, ids: [outcome.id], commit: COMMIT };
  await applyExplainerReport(run, { findings: [outcome] }, "earlier", { root: store.root });
}

const storedFindings = (): Promise<Finding[]> => readFindings(exploration, { root: store.root });

const reportOf = (findings: Outcome[]): string => blockReport({ findings });

async function explainByPlan({ params }: FactoryCall): Promise<FactoryReply> {
  const explainersBefore = [...startedExplainers];
  const findingIds = params.task.split("\n", 1)[0]!.match(/finding-\d+/g)!;
  startedExplainers.push({ findingIds, concern: params.task, type: params.type, answer: params.answer });
  const outcomes = findingIds.flatMap((id) => {
    const isRetry = explainersBefore.some((explainer) => explainer.findingIds.includes(id));
    const planned = (isRetry ? scoutPlan.retry : scoutPlan.first)?.[id] ?? [];
    return [planned].flat().map((outcome) => ({ id, ...outcome }));
  });
  const { answersAfterDuplicate } = scoutPlan;
  if (answersAfterDuplicate !== undefined && findingIds.includes(answersAfterDuplicate)) await storedDuplicate();
  return finishedScoutReply({ id: `scout-${explainersBefore.length + 1}`, ...typedAnswer({ findings: outcomes }) });
}

async function storedDuplicate(): Promise<void> {
  const findingsPath = join(process.env.MEMORY_STORE_ROOT!, exploration, "findings.jsonl");
  const deadlineMs = Date.now() + 4000;
  while (!readFileSync(findingsPath, "utf8").includes('"status":"duplicate"')) {
    if (Date.now() > deadlineMs) throw new Error("no duplicate was stored");
    await Bun.sleep(10);
  }
}

async function answerOpenScout(scoutId: string): Promise<FactoryReply> {
  const report = scoutPlan.openReports?.[scoutId];
  if (report === undefined) throw new Error(`scout ${scoutId} is not known`);
  return finishedScoutReply({ id: scoutId, report });
}
