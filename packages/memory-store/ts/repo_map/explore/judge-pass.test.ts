/**
 * Tests of ./judge-pass.ts on a temporary repository and store, with a `factory` that plays judges within the test's process.
 *
 * - The fake factory answers a `scouts.start` with the plan's judgements on the findings listed in the concern: `first`
 *   for a finding no judge was started for before, else `retry`; a finding without an entry is left out of the report
 * - A judge of the finding `answersAfterDuplicate` answers only once the store holds a duplicate, which fixes the order of
 *   two judges of one round
 * - `scouts.get` answers the judges an aborted run left open; any other one fails, so that scout may still run
 */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { addFindings, readFindings, settleFindings, type Finding, type FindingProposal } from "memory-store/exploration";
import { cleanUpTestWorld, createRepository, createTemporaryDirectory } from "../module-map/test-support.ts";
import { blockReport, finishedScoutReply, listedItemsOf, playFactory, type FactoryCall, type FactoryReply } from "../populate/test-support.ts";
import { resolveStore, type ResolvedStore } from "../store.ts";
import { explorationPath, openRunExploration } from "./findings.ts";
import { judgePass } from "./judge-pass.ts";
import { readScoutLog, recordStartedScout } from "./records.ts";
import type { ExplorePassOptions } from "./types.ts";

const { run: judgeFindings, plan: planJudgement } = judgePass;

const OPEN_SCOUT = "open-scout";
const CONFIRMED = { status: "confirmed", reason: "seen in the source", impact: "medium", gain: "medium", complexity: "small" };
const REJECTED = { status: "rejected", reason: "a caller guards it", impact: "medium" };

const PROPOSAL: FindingProposal = {
  title: "Lock leaks", category: "structure", impact: "high", area: "src/store", problem: "no `finally`",
  evidence: [{ file: "src/store/lock.ts", line: 1 }], boundary: [],
};
const shownIn = (file: string): Partial<FindingProposal> => ({ evidence: [{ file, line: 1 }] });

type Judgement = Record<string, unknown>;

interface FakePlan {
  /** By finding id; a list puts several judgements on the finding into the report. */
  first?: Record<string, Judgement | Judgement[]>;
  retry?: Record<string, Judgement | Judgement[]>;
  answersAfterDuplicate?: string;
  /** By scout id. */
  openReports?: Record<string, string>;
}

interface StartedJudge {
  findingIds: string[];
  concern: string;
}

const savedStoreRoot = process.env.MEMORY_STORE_ROOT;
let world: string;
let repositoryDir: string;
let store: ResolvedStore;
let exploration: string;
let scoutPlan: FakePlan;
/** In start order. */
let startedJudges: StartedJudge[];

beforeEach(async () => {
  world = createTemporaryDirectory();
  process.env.MEMORY_STORE_ROOT = createTemporaryDirectory();
  scoutPlan = {};
  startedJudges = [];
  repositoryDir = createRepository();
  store = await resolveStore(repositoryDir);
  exploration = await openRunExploration(store, "first");
  playFactory(join(world, "factory"), judgeByPlan, answerOpenScout);
});

afterEach(() => {
  if (savedStoreRoot === undefined) delete process.env.MEMORY_STORE_ROOT;
  else process.env.MEMORY_STORE_ROOT = savedStoreRoot;
  cleanUpTestWorld();
});

describe("judgeFindings", () => {
  test("verdicts set status, reason, final impact and the link of a duplicate", async () => {
    const [confirmed, rejected, duplicate] = await propose({}, {}, {});
    const duplicateJudgement = { status: "duplicate", reason: "the same lock", impact: "high", duplicate_of: confirmed };
    scoutPlan = { first: { [confirmed]: CONFIRMED, [rejected]: REJECTED, [duplicate]: duplicateJudgement } };

    const outcome = await judgeFindings(options());

    expect(outcome).toMatchObject({ confirmed: [confirmed], rejected: [rejected], duplicates: [duplicate], unjudged: [] });
    expect(outcome.scoutRuns).toHaveLength(1);
    expect(await storedFindings()).toMatchObject([
      { id: confirmed, status: "confirmed", status_reason: CONFIRMED.reason, impact: "medium" },
      { id: rejected, status: "rejected", status_reason: REJECTED.reason, impact: "medium" },
      { id: duplicate, status: "duplicate", status_reason: "the same lock", impact: "high", duplicate_of: confirmed },
    ]);
  });

  const faults: [string, Judgement | Judgement[], string][] = [
    ["left out", [], "no judgement"],
    ["named twice", [CONFIRMED, REJECTED], "more than once"],
    ["a duplicate of an unknown finding", { ...CONFIRMED, status: "duplicate", duplicate_of: "finding-99" }, "finding-99"],
    ["a duplicate without its original", { ...CONFIRMED, status: "duplicate" }, "duplicate_of"],
    ["an original for a confirmed one", { ...CONFIRMED, duplicate_of: "finding-1" }, "duplicate_of"],
  ];
  test.each(faults)("a finding %s alone gets one retry and is then unjudged", async (_case, judgements, reason) => {
    const [sound, faulty] = await propose({}, {});
    scoutPlan = { first: { [sound]: CONFIRMED, [faulty]: judgements }, retry: { [faulty]: judgements } };

    const outcome = await judgeFindings(options());

    expect(outcome).toMatchObject({ confirmed: [sound], unjudged: [{ name: faulty }] });
    const [{ reason: unjudgedReason }] = outcome.unjudged;
    expect(unjudgedReason).toContain(reason);
    const judges = startedJudges;
    expect(judges.map(({ findingIds }) => findingIds)).toEqual([[sound, faulty], [faulty]]);
    expect(judges[1].concern).toContain(unjudgedReason);
    expect(await storedFindings()).toMatchObject([{ status: "confirmed" }, { status: "proposed" }]);
  });

  test("a report with a fault in its form settles nothing, and the retry does", async () => {
    const [first, second] = await propose({}, {});
    scoutPlan = { first: { [first]: REJECTED, [second]: { ...CONFIRMED, impact: "low" } }, retry: { [first]: CONFIRMED, [second]: CONFIRMED } };

    expect(await judgeFindings(options())).toMatchObject({ confirmed: [first, second], rejected: [], unjudged: [] });
  });

  test("a duplicate of a finding the store or the same report rejects is judged on its own by the retry", async () => {
    const [rejectedBefore, rejectedNow, ofStored, ofReported] = await propose({}, {}, {}, {});
    await settleFindings(exploration, [{ id: rejectedBefore, status: "rejected", status_reason: "no" }], "judge", { root: store.root });
    const duplicateOf = (original: string) => ({ status: "duplicate", reason: "the same lock", impact: "high", duplicate_of: original });
    scoutPlan = {
      first: { [rejectedNow]: REJECTED, [ofStored]: duplicateOf(rejectedBefore), [ofReported]: duplicateOf(rejectedNow) },
      retry: { [ofStored]: CONFIRMED, [ofReported]: CONFIRMED },
    };

    expect(await judgeFindings(options())).toMatchObject({ confirmed: [ofStored, ofReported], rejected: [rejectedNow], duplicates: [], unjudged: [] });
    expect(startedJudges.map(({ findingIds }) => findingIds)).toEqual([[rejectedNow, ofStored, ofReported], [ofStored, ofReported]]);
  });

  describe("a duplicate whose original another judge of the run rejects afterwards", () => {
    let duplicate: string;
    let original: string;
    let plan: FakePlan;

    beforeEach(async () => {
      const fillers = await propose(...Array.from({ length: 9 }, () => ({ area: "src/a" })));
      [duplicate, original] = await propose({ area: "src/a" }, { area: "src/b" });
      const duplicateJudgement = { status: "duplicate", reason: "the same lock", impact: "high", duplicate_of: original };
      const fillerJudgements = Object.fromEntries(fillers.map((id) => [id, CONFIRMED]));
      plan = {
        first: { ...fillerJudgements, [duplicate]: duplicateJudgement, [original]: REJECTED },
        answersAfterDuplicate: original,
      };
    });

    test("gets a judgement of its own", async () => {
      scoutPlan = { ...plan, retry: { [duplicate]: CONFIRMED } };

      const outcome = await judgeFindings(options());

      expect(outcome).toMatchObject({ confirmed: expect.arrayContaining([duplicate]), rejected: [original], duplicates: [], unjudged: [] });
      expect(outcome.scoutRuns).toHaveLength(3);
      const secondLook = startedJudges[2];
      expect(secondLook.findingIds).toEqual([duplicate]);
      expect(secondLook.concern).toContain(`${original}, which is rejected`);
    });

    test("is unjudged when its new judges give no verdict, and the run ends", async () => {
      scoutPlan = plan;

      const outcome = await judgeFindings(options());

      expect(outcome).toMatchObject({ rejected: [original], duplicates: [], unjudged: [{ name: duplicate, reason: expect.stringContaining("no judgement") }] });
      expect(startedJudges.slice(2).map(({ findingIds }) => findingIds)).toEqual([[duplicate], [duplicate]]);
    });
  });

  test("a duplicate an earlier run left without its original is due, and its rejection makes its own duplicate due", async () => {
    const [rejected, duplicate, ofDuplicate] = await propose({}, {}, {});
    const verdict = { status_reason: "the same lock" };
    await settleFindings(exploration, [
      { ...verdict, id: ofDuplicate, status: "duplicate", duplicate_of: duplicate },
      { ...verdict, id: duplicate, status: "duplicate", duplicate_of: rejected },
      { ...verdict, id: rejected, status: "rejected" },
    ], "judge", { root: store.root });
    scoutPlan = { first: { [duplicate]: REJECTED, [ofDuplicate]: CONFIRMED } };

    expect(await planJudgement(options())).toEqual({ groups: [[duplicate]] });
    expect(await judgeFindings(options())).toMatchObject({ confirmed: [ofDuplicate], rejected: [duplicate], duplicates: [], unjudged: [] });
    expect(startedJudges.map(({ findingIds }) => findingIds)).toEqual([[duplicate], [ofDuplicate]]);
  });

  test("of two duplicates that lost their original, one report can make the later one the original", async () => {
    const [rejected, first, second] = await propose({}, {}, {});
    const verdict = { status_reason: "the same lock" };
    await settleFindings(exploration, [
      { ...verdict, id: first, status: "duplicate", duplicate_of: rejected },
      { ...verdict, id: second, status: "duplicate", duplicate_of: rejected },
      { ...verdict, id: rejected, status: "rejected" },
    ], "judge", { root: store.root });
    scoutPlan = { first: { [first]: { ...CONFIRMED, status: "duplicate", duplicate_of: second }, [second]: CONFIRMED } };

    expect(await judgeFindings(options())).toMatchObject({ confirmed: [second], duplicates: [first], unjudged: [] });
    expect(startedJudges).toHaveLength(1);
  });

  test("a judge settles no finding outside its group", async () => {
    const [own, foreign] = await propose({}, shownIn("docs/a.md"));
    scoutPlan = { first: { [own]: [{ ...CONFIRMED }, { ...REJECTED, id: foreign }] } };

    expect(await judgeFindings(options({ scope: ["src"] }))).toMatchObject({ confirmed: [own], rejected: [], unjudged: [] });
    expect(await storedFindings()).toMatchObject([{ status: "confirmed" }, { status: "proposed" }]);
  });

  test("settled findings and those outside the scope are given to no judge", async () => {
    // One shown by a command alone lies where its area does
    const byCommand = { evidence: [{ command: "ls *.lock", output: "a.lock" }] };
    const [settled, outside, open] = await propose({}, shownIn("src/storefront.ts"), byCommand);
    await settleFindings(exploration, [{ id: settled, status: "rejected", status_reason: "no" }], "judge", { root: store.root });
    scoutPlan = { first: { [open]: CONFIRMED } };

    const outcome = await judgeFindings(options({ scope: ["src/store"] }));

    expect(outcome).toMatchObject({ confirmed: [open], rejected: [], unjudged: [] });
    expect(startedJudges.map(({ findingIds }) => findingIds)).toEqual([[open]]);
    expect((await storedFindings()).find(({ id }) => id === outside)?.status).toBe("proposed");
  });

  test("a judge an aborted run left open settles its findings, and only those it missed get a new one", async () => {
    const [settledBefore, missed] = await propose({}, {});
    await recordStartedScout(store, { scoutId: OPEN_SCOUT, exploration, job: { kind: "judge", findingIds: [settledBefore, missed] } });
    // The aborted run had applied the report's verdict and not yet settled the scout
    await settleFindings(exploration, [{ id: settledBefore, status: "rejected", status_reason: "no" }], OPEN_SCOUT, { root: store.root });
    const report = reportOf([{ id: settledBefore, ...REJECTED }]);
    scoutPlan = { first: { [missed]: CONFIRMED }, openReports: { [OPEN_SCOUT]: report } };

    expect(await judgeFindings(options())).toMatchObject({ confirmed: [missed], unjudged: [] });

    expect(startedJudges).toMatchObject([{ findingIds: [missed], concern: expect.stringContaining("no judgement") }]);
    expect((await readScoutLog(store, exploration)).open).toEqual([]);
  });

  test("a finding whose judge may still run gets no other one and is unjudged", async () => {
    const [held, free] = await propose({}, {});
    await recordStartedScout(store, { scoutId: OPEN_SCOUT, exploration, job: { kind: "judge", findingIds: [held] } });
    scoutPlan = { first: { [free]: CONFIRMED } };

    expect(await judgeFindings(options())).toMatchObject({ confirmed: [free], unjudged: [{ name: held }] });
    expect(startedJudges.map(({ findingIds }) => findingIds)).toEqual([[free]]);
  });
});

describe("planJudgement", () => {
  test("small neighbouring areas share a judge up to ten findings, and nothing is started", async () => {
    const proposeInArea = (area: string, count: number) => propose(...Array.from({ length: count }, () => ({ area })));
    const routes = await proposeInArea("src/routes", 2);
    const editor = await proposeInArea("src/editor", 9);
    const chats = await proposeInArea("src/chats", 3);
    const agents = await proposeInArea("src/agents", 7);

    const { groups } = await planJudgement(options());

    expect(groups).toEqual([[...agents, ...chats], editor, routes]);
    expect(startedJudges).toEqual([]);
    expect((await storedFindings()).every(({ status }) => status === "proposed")).toBe(true);
  });

  test("an area with more than ten findings is divided, one boundary's findings together", async () => {
    const boundary = ["src/store", "src/routes"];
    const storeIds = await propose({ boundary }, ...Array.from({ length: 10 }, () => ({})), { boundary: [...boundary].reverse() });
    const [otherArea] = await propose({ area: "src/chats" });
    const [firstOfBoundary, lastOfBoundary] = [storeIds[0], storeIds[11]];

    const { groups } = await planJudgement(options());

    expect(groups).toEqual([[otherArea], storeIds.slice(1, 11), [firstOfBoundary, lastOfBoundary]]);
  });

  test("an exploration not started yet has nothing to judge and stays unstarted", async () => {
    const unstarted = explorationPath(store, "second");
    expect(await planJudgement(options({ exploration: unstarted }))).toEqual({ groups: [] });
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

const storedFindings = (): Promise<Finding[]> => readFindings(exploration, { root: store.root });

const reportOf = (judgements: Judgement[]): string => ["```json", JSON.stringify({ judgements }), "```"].join("\n");

async function judgeByPlan({ params }: FactoryCall): Promise<FactoryReply> {
  const judgesBefore = [...startedJudges];
  const findingIds = listedItemsOf(params);
  startedJudges.push({ findingIds, concern: params.concern });
  const judgements = findingIds.flatMap((id) => {
    const isRetry = judgesBefore.some((judge) => judge.findingIds.includes(id));
    const planned = (isRetry ? scoutPlan.retry : scoutPlan.first)?.[id] ?? [];
    return [planned].flat().map((judgement) => ({ id, ...judgement }));
  });
  const { answersAfterDuplicate } = scoutPlan;
  if (answersAfterDuplicate !== undefined && findingIds.includes(answersAfterDuplicate)) await storedDuplicate();
  return finishedScoutReply({ id: `scout-${judgesBefore.length + 1}`, report: blockReport({ judgements }) });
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
