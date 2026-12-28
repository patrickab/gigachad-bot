/** When the explainer of a repository runs on which findings, on a real log with a clock and an agent of the test's own. */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  addFindings, explanationState, isCleanUpRunning, isClosedByExplainer, readFindings, reopenFindings, reportFinding, requestCleanUp, resolveFindings, startExploration,
  type AgentAnswer, type Finding, type FindingOutcome, type FindingReport,
} from "memory-store/exploration";
import { until } from "../base/base-test-kit.ts";
import { COOLDOWN_MS, readQueueRecord, runExplainerQueue, writeQueueRecord, type ExplainerQueue } from "./explainer-queue.ts";

const REPOSITORY = "shop";
const REPORTED = "shop/explorations/reported";
const SEARCH = "shop/explorations/search";
const REASON = "seen in a.ts:1";

type Answer = (ids: string[]) => Promise<AgentAnswer>;
type Run = { ids: string[]; startedAfterMs: number };

let root: string;
let savedRoot: string | undefined;
let runs: Run[];
let elapsedMs: number;
/** What happens during a cooldown, by the time since the queue's start. */
let arrivals: { afterMs: number; arrive: () => Promise<unknown> }[];

beforeEach(async () => {
  savedRoot = process.env.MEMORY_STORE_ROOT;
  root = await mkdtemp(join(tmpdir(), "explainer-queue-"));
  process.env.MEMORY_STORE_ROOT = root;
  runs = [];
  elapsedMs = 0;
  arrivals = [];
});
afterEach(async () => {
  process.env.MEMORY_STORE_ROOT = savedRoot;
  await rm(root, { recursive: true, force: true });
});

const real = (id: string): FindingOutcome => ({
  id, outcome: "real", reason: REASON, gain: "high", complexity: "small",
  explanation: { problem: "It is slow", impact: "Everyone", solutions: [{ title: "Cache", description: "Keep it", effort: "small" }], recommended: 0, recommendation: "Simple" },
});
const fixed = (id: string): FindingOutcome => ({ id, outcome: "fixed", reason: REASON });

/** An agent's typed answer to a run on `ids`: what `outcomeOf` says of each. */
const answerWith = (outcomeOf: (id: string) => FindingOutcome): Answer => async (ids) =>
  ({ report: "Checked.", answer: { findings: ids.map(outcomeOf) } });
/** The same from an agent of an older release: a JSON block in its report. */
const blockAnswerWith = (outcomeOf: (id: string) => FindingOutcome): Answer => async (ids) =>
  ({ report: `Checked.\n\`\`\`json\n${JSON.stringify({ findings: ids.map(outcomeOf) })}\n\`\`\``, answer: null });
const died = () => Promise.reject(new Error("the model is gone"));
const never = () => new Promise<AgentAnswer>(() => {});

/** The queue of the repository, whose agents answer with `answer`. */
function queueWith(answer: (ids: string[], run: number) => Promise<AgentAnswer>): ExplainerQueue {
  const startedAt = Date.now();
  return {
    repository: REPOSITORY,
    dir: join(root, "queue"),
    agent: {
      headCommit: async () => "abcdef1",
      start: async (brief) => {
        const ids = brief.split("\n", 1)[0]!.match(/finding-\d+/g)!;
        runs.push({ ids, startedAfterMs: elapsedMs });
        return String(runs.length);
      },
      answer: (id) => answer(runs[Number(id) - 1]!.ids, Number(id)),
    },
    clock: {
      now: () => startedAt + elapsedMs,
      sleep: async (milliseconds) => {
        elapsedMs += milliseconds;
        const due = arrivals.filter(({ afterMs }) => afterMs <= elapsedMs);
        arrivals = arrivals.filter((arrival) => !due.includes(arrival));
        for (const { arrive } of due) await arrive();
      },
    },
  };
}

/** Reports a finding whose title and only file are `title`. */
const report = (title: string, fields: Partial<FindingReport> = {}) =>
  reportFinding(REPOSITORY, { category: "bug", impact: "high", title, problem: "It fails", evidence: [{ file: title, line: 1 }], ...fields }, { session: "s", by: "coder" });
async function reportSome(count: number, prefix = "file", fields: Partial<FindingReport> = {}): Promise<void> {
  for (let index = 1; index <= count; index += 1) await report(`${prefix}-${index}`, fields);
}
const findingOf = async (id: string, log = REPORTED): Promise<Finding> => (await readFindings(log)).find((finding) => finding.id === id)!;
const idsOfRuns = () => runs.map(({ ids }) => ids);
const idRange = (from: number, to: number) => Array.from({ length: to - from + 1 }, (_, index) => `finding-${from + index}`);

test("a single finding is explained at once, without a cooldown", async () => {
  await report("a.ts");
  await runExplainerQueue(queueWith(answerWith(real)));

  expect(runs).toEqual([{ ids: ["finding-1"], startedAfterMs: 0 }]);
  expect(await findingOf("finding-1")).toMatchObject({ status: "confirmed", by: "scout:1", explanation: { recommended: 0 } });
  expect(elapsedMs).toBe(0);
});

test("what waits when a run ends goes in batches of five, critical first, then the oldest; without arrivals the cooldown ends it", async () => {
  await reportSome(7);
  await report("worst", { impact: "critical" });
  await runExplainerQueue(queueWith(answerWith(real)));

  expect(idsOfRuns()).toEqual([["finding-8"], idRange(1, 5), idRange(6, 7)]);
  expect(elapsedMs).toBe(COOLDOWN_MS);
  expect(await readQueueRecord(join(root, "queue"))).toMatchObject({ isBatching: false, coolingDownUntil: null });
});

test.each([
  ["few findings of a cooldown are explained together at its end, and cool down again", 1, 1, COOLDOWN_MS, 2 * COOLDOWN_MS],
  ["the fifth finding of a cooldown starts the run at once", 4, 1, 65_000, 65_000 + COOLDOWN_MS],
])("%s", async (_name, first, second, startedAfterMs, endedAfterMs) => {
  await reportSome(3);
  arrivals = [
    { afterMs: 30_000, arrive: () => reportSome(first, "early") },
    { afterMs: 65_000, arrive: () => reportSome(second, "late") },
  ];
  await runExplainerQueue(queueWith(answerWith(real)));

  expect(runs.slice(2)).toEqual([{ ids: idRange(4, 3 + first + second), startedAfterMs }]);
  expect(elapsedMs).toBe(endedAfterMs);
});

test.each<[string, Answer, string]>([
  ["whose agent failed", died, "the model is gone"],
  ["whose agent left it out", answerWith(() => real("finding-9")), "no outcome"],
])("a finding of a run %s is tried once more and then left open with its note", async (_name, answer, note) => {
  await report("a.ts");
  await runExplainerQueue(queueWith(answer));

  expect(idsOfRuns()).toEqual([["finding-1"], ["finding-1"]]);
  const finding = await findingOf("finding-1");
  expect(finding).toMatchObject({ status: "proposed", closed_by: null });
  expect(explanationState(finding, REPORTED)).toBe("failed");
  expect(finding.explain_failures.at(-1)!.reason).toContain(note);
});

test("a report the log refuses fails the run instead of being applied again by every wake", async () => {
  await report("a.ts");
  const queue = queueWith(answerWith(fixed));
  // Without a commit the log refuses to store a finding as fixed.
  queue.agent.headCommit = () => Promise.reject(new Error("no commit"));
  await runExplainerQueue(queue);

  expect(explanationState(await findingOf("finding-1"), REPORTED)).toBe("failed");
  expect((await readQueueRecord(queue.dir)).current).toBeNull();
});

test.each<[string, string]>([["reported findings", REPORTED], ["an exploration", SEARCH]])(
  "the run ends when the log of %s is deleted while its agent is at work",
  async (_name, log) => {
    if (log === REPORTED) await report("a.ts");
    else {
      await searchFinding("a.ts");
      await requestCleanUp(REPOSITORY);
    }
    const queue = queueWith(async (ids) => {
      await rm(join(root, log), { recursive: true });
      return answerWith(real)(ids);
    });
    await runExplainerQueue(queue);

    expect(runs).toHaveLength(1);
    expect((await readQueueRecord(queue.dir)).current).toBeNull();
  },
);

test("a finding that is not real is closed, a near duplicate merged and an exact repeat only counted", async () => {
  await report("a.ts");
  await report("a.ts");
  await report("b.ts");
  await report("near a.ts");
  const outcomes: Record<string, FindingOutcome> = {
    "finding-1": real("finding-1"),
    "finding-2": { id: "finding-2", outcome: "not-real", reason: REASON },
    "finding-3": { id: "finding-3", outcome: "duplicate", duplicate_of: "finding-1", reason: REASON },
  };
  await runExplainerQueue(queueWith(answerWith((id) => outcomes[id]!)));

  expect(idsOfRuns()).toEqual([["finding-1"], ["finding-2", "finding-3"]]);
  expect(await readFindings(REPORTED)).toMatchObject([
    { status: "confirmed", sightings: [{}, {}, {}] },
    { status: "rejected", status_reason: REASON, closed_by: "explainer" },
    { status: "duplicate", duplicate_of: "finding-1" },
  ]);
});

/** Starts the exploration `SEARCH` with one finding per title. */
async function searchFinding(...titles: string[]): Promise<void> {
  await startExploration(SEARCH, { goal: "g", yardstick: "y", repository: REPOSITORY });
  const proposals = titles.map((title) => ({ category: "bug", impact: "high" as const, title, area: "", problem: "p", evidence: [{ file: title, line: 1 }], boundary: [] }));
  await addFindings(SEARCH, proposals, "finder");
}

test("medium findings and those of an exploration start no run", async () => {
  await report("a.ts", { impact: "medium" });
  await searchFinding("b.ts");
  await runExplainerQueue(queueWith(answerWith(real)));

  expect(runs).toEqual([]);
});

/** Runs `queue` until its agent of run `count` is at work, and leaves it there, as a process that died. */
async function dieInRun(queue: ExplainerQueue, count: number): Promise<void> {
  void runExplainerQueue(queue);
  await until(async () => (await readQueueRecord(queue.dir)).current?.agent === String(count));
}

test("a restart takes the answer of the run in progress instead of starting another", async () => {
  await report("a.ts");
  await dieInRun(queueWith(never), 1);
  await runExplainerQueue(queueWith(answerWith(real)));

  expect(idsOfRuns()).toEqual([["finding-1"]]);
  expect(await findingOf("finding-1")).toMatchObject({ status: "confirmed" });
});

test("a run in progress whose agent left only a JSON block in its report is applied too", async () => {
  await report("a.ts");
  await dieInRun(queueWith(never), 1);
  await runExplainerQueue(queueWith(blockAnswerWith(real)));

  expect(await findingOf("finding-1")).toMatchObject({ status: "confirmed", by: "scout:1" });
});

test.each<[string, Answer, number]>([
  ["a report", answerWith(real), 1],
  ["a second failure", died, 2],
])("a process that dies after it stored %s, before the run was cleared, stores it once", async (_name, answer, lastRun) => {
  await report("a.ts");
  await dieInRun(queueWith((ids, run) => (run < lastRun ? answer(ids) : never())), lastRun);
  const inProgress = await readQueueRecord(join(root, "queue"));
  await runExplainerQueue(queueWith(answer));
  const stored = await findingOf("finding-1");

  await writeQueueRecord(join(root, "queue"), inProgress);
  await runExplainerQueue(queueWith(answer));
  expect(await findingOf("finding-1")).toEqual(stored);
  expect(runs).toHaveLength(lastRun);
});

test("a clean-up goes over every log in several runs, also after a restart, and leaves a reopened finding alone", async () => {
  await reportSome(12, "file", { impact: "medium" });
  await resolveFindings(REPORTED, ["finding-2"], { resolution: "dropped", reason: "no" }, "user");
  await reopenFindings(REPORTED, ["finding-2"], "user");
  const reopened = await findingOf("finding-2");
  await searchFinding("a.ts", "b.ts");
  await requestCleanUp(REPOSITORY);

  const closeFirst = answerWith((id) => (id === "finding-1" ? fixed(id) : real(id)));
  await dieInRun(queueWith((ids, run) => (run === 1 ? closeFirst(ids) : never())), 2);
  expect(await isCleanUpRunning(REPOSITORY)).toBe(true);
  await runExplainerQueue(queueWith(closeFirst));

  expect(idsOfRuns()).toEqual([["finding-1", ...idRange(3, 11)], ["finding-12"], ["finding-1", "finding-2"]]);
  for (const log of [REPORTED, SEARCH]) {
    const closed = await findingOf("finding-1", log);
    expect(closed).toMatchObject({ resolution: "fixed", resolution_reason: REASON });
    expect(isClosedByExplainer(closed)).toBe(true);
  }
  expect(await findingOf("finding-2")).toEqual(reopened);
  expect(await findingOf("finding-2", SEARCH)).toMatchObject({ status: "proposed", explanation: null, checked_on: expect.stringMatching(/Z$/) });
  expect(await isCleanUpRunning(REPOSITORY)).toBe(false);
});

test("a clean-up skips a finding missed twice and ends", async () => {
  await report("a.ts", { impact: "medium" });
  await requestCleanUp(REPOSITORY);
  await runExplainerQueue(queueWith(died));

  expect(idsOfRuns()).toEqual([["finding-1"], ["finding-1"]]);
  expect(await isCleanUpRunning(REPOSITORY)).toBe(false);
});

test("a finding waiting in a cooldown is explained before the next run of a clean-up", async () => {
  await reportSome(3);
  await report("medium", { impact: "medium" });
  arrivals = [{ afterMs: 5_000, arrive: async () => { await report("new"); await requestCleanUp(REPOSITORY); } }];
  await runExplainerQueue(queueWith(answerWith(real)));

  expect(runs.slice(2)).toEqual([
    { ids: ["finding-5"], startedAfterMs: 5_000 },
    { ids: idRange(1, 4), startedAfterMs: 5_000 },
  ]);
});
