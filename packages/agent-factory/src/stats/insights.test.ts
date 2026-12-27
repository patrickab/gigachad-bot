/**
 * The `insights` answer (`insights.ts`): its pure core over fixture waves (summaries, outliers, tasks, cache share,
 * lanes, trend and the run-facts sections), and through the action the window of its `machine` section.
 */
import { describe, expect, test } from "bun:test";
import type { AgentType, CoderFigures, SessionFigures, WaveTableRow } from "../answers.ts";
import { recordRunFact, type LaunchFact, type RunFacts, type RuntimeSpan } from "../base/run-facts.ts";
import { callAction } from "../core.ts";
import { recordWaveKept } from "../wave/wave-kept.ts";
import { appendWaveEvent, readWave } from "../wave/wave-store.ts";
import { useWaveFixture, WAVE, waveRepo } from "../wave/wave-test-kit.ts";
import { contextOf, overheadOf, parallelismOf, toolInputOf, waitingOf } from "./insights-roles.ts";
import { errorsOf } from "./insights-errors.ts";
import { specificationsOf } from "./insights-specs.ts";
import { insightsOf, type InsightWave, type PlanLanding } from "./insights.ts";
import type { ToolFailure } from "../agents/tool-failures.ts";

const AT = "2025-01-01T12:00:00.000Z";
const BEGAN = "2025-01-01T10:00:00.000Z";
const EMPTY_FACTS: RunFacts = { coveredWaves: [], launches: [], spans: [], gates: [], providerEvents: [], specInputs: [], merges: [], waves: [], contextChanges: [], orchestratorTurns: [], handOvers: [], commands: [], agentReadings: [], machineSamples: [] };
const WINDOW = { from: BEGAN, to: AT };
const NO_FACTS = { facts: EMPTY_FACTS, window: WINDOW, failures: null };

type RowFixture = { role: AgentType; id: string; wallMs?: number | null; cost?: number | null; output?: number; input?: Partial<SessionFigures["input"]>; rounds?: number };

function row({ role, id, wallMs = null, cost = null, output = 0, input = {}, rounds }: RowFixture): WaveTableRow {
  const figures: SessionFigures = {
    output: { total: output, reasoning: 0, toolArguments: 0, text: output },
    input: { total: 0, cacheRead: 0, cacheWrite: 0, uncached: 0, ...input },
    tools: {},
    failedCalls: 1,
    turns: 2,
    peakContext: 0,
    waitingMs: 0,
  };
  const coder: CoderFigures | undefined =
    rounds === undefined ? undefined : { outputBeforeFirstChange: null, linesChanged: null, linesPerThousandOutput: null, rounds: Array.from({ length: rounds }, (_, index) => ({ round: index + 2, trigger: "review" })) };
  return { role, name: `${role} ${id}`, id, tier: null, model: null, figures, wallMs, cost, ...(coder === undefined ? {} : { coder }) };
}

function run(id: string, type: AgentType, task: string | null, cost: number | null, started = BEGAN, time: number | null = null): InsightWave["runs"][number] {
  return { id, type, task, started, time, usage: cost === null ? null : { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, cost } };
}

function wave(id: string, parts: Partial<InsightWave> = {}): InsightWave {
  return { id, tag: `tag/${id}`, plan: "", began: BEGAN, ended: "2025-01-01T11:00:00.000Z", table: { wave: id, tag: `tag/${id}`, plan: "", at: AT, rows: [], byRole: {}, flow: { coders: null, longestChain: null, idleMs: 0 }, estimated: "note" }, runs: [], tasks: [], titles: {}, specifications: [], mergedAt: null, queued: { ms: 0, since: null }, mergeHold: { ms: 0, since: null }, reviews: [], rests: { phases: [], questions: [], isAtRest: true }, ...parts };
}

function withRows(id: string, rows: WaveTableRow[], parts: Partial<InsightWave> = {}): InsightWave {
  const base = wave(id, parts);
  return { ...base, table: { ...base.table, rows } };
}

const doneTask = (key: string, time: number | null) => ({ key, id: `id-${key}`, state: "done" as const, time });

describe("insightsOf", () => {
  test.each([
    ["one value gives five equal numbers", [5], { min: 5, q1: 5, median: 5, q3: 5, max: 5, n: 1 }],
    ["quartiles interpolate between closest ranks", [4, 1, 3, 2], { min: 1, q1: 1.75, median: 2.5, q3: 3.25, max: 4, n: 4 }],
    ["an odd count hits ranks exactly", [10, 30, 20, 50, 40], { min: 10, q1: 20, median: 30, q3: 40, max: 50, n: 5 }],
  ])("five-number summary: %s", (_, durations, expected) => {
    const tasks = durations.map((duration, index) => doneTask(`t${index}`, duration));
    const answer = insightsOf({ scope: "all", waves: [wave("w1", { tasks })], landings: [], at: AT, ...NO_FACTS });
    expect(answer.taskBox.durationMs).toEqual(expected);
  });

  test.each([
    ["a value above Q3 + 1.5 × IQR is an outlier", [1, 2, 3, 4, 100], ["scout:4"]],
    ["a value exactly at the threshold is not", [1, 2, 3, 4, 7], []],
  ])("outliers per role on wallMs and output, never on cost: %s", (_, values, expectedAgents) => {
    const rows = values.map((value, index) => row({ role: "scout", id: `scout:${index}`, wallMs: value, output: value, cost: index === 0 ? 1000 : 1 }));
    const otherRole = row({ role: "coder", id: "coder:a", wallMs: 1, output: 1 });
    const answer = insightsOf({ scope: "all", waves: [withRows("w1", [...rows, otherRole])], landings: [], at: AT, ...NO_FACTS });
    const outliers = answer.roles.scout!.outliers;
    expect(outliers.filter((outlier) => outlier.metric === "wallMs").map((outlier) => outlier.agent)).toEqual(expectedAgents);
    expect(outliers.filter((outlier) => outlier.metric === "output").map((outlier) => outlier.agent)).toEqual(expectedAgents);
    expect(outliers.every((outlier) => outlier.wave === "w1" && outlier.tag === "tag/w1" && outlier.roleMedian === 3)).toBe(true);
    expect(answer.roles.coder!.outliers).toEqual([]);
  });

  test("a task's cost counts its own runs and scouts, not reviews; rounds from its coder row; pending tasks are left out", () => {
    const tasks = [doneTask("a", 600), { key: "b", id: "id-b", state: "cancelled" as const, time: null }, { key: "c", id: "id-c", state: "pending" as const, time: null }];
    const runs = [run("coder:id-a", "coder", "id-a", 2), run("scout:s1", "scout", "id-a", 0.5), run("reviewer:w1", "reviewer", null, 5)];
    const rows = [row({ role: "coder", id: "coder:id-a", cost: 2, rounds: 2 }), row({ role: "reviewer", id: "reviewer:w1", cost: 5 })];
    const answer = insightsOf({ scope: "all", waves: [withRows("w1", rows, { tasks, runs, titles: { a: "Task A", b: "Task B", c: "Task C" } })], landings: [], at: AT, ...NO_FACTS });
    expect(answer.tasks).toEqual([
      { wave: "w1", key: "a", title: "Task A", durationMs: 600, cost: 2.5, rounds: 3 },
      { wave: "w1", key: "b", title: "Task B", durationMs: null, cost: null, rounds: 0 },
    ]);
    expect(answer.taskTimes.map(({ wave, key }) => [wave, key])).toEqual([["w1", "a"], ["w1", "b"]]);
    expect(answer.totals).toEqual({ cost: 7, wallMs: 3_600_000, tasks: 2, cacheShare: null });
  });

  test("cache share is cache reads over every input token of every row; a role's tokens by kind sum its rows", () => {
    const rows = [row({ role: "coder", id: "coder:a", output: 5, input: { uncached: 10, cacheRead: 20 } }), row({ role: "coder", id: "coder:b", output: 7 }), row({ role: "reviewer", id: "reviewer:w1", input: { cacheRead: 10, cacheWrite: 10 } })];
    const answer = insightsOf({ scope: "all", waves: [withRows("w1", rows)], landings: [], at: AT, ...NO_FACTS });
    expect(answer.totals.cacheShare).toBe(0.6);
    expect(answer.roles.coder!.input).toEqual({ total: 0, cacheRead: 20, cacheWrite: 0, uncached: 10 });
    expect(answer.roles.coder!.tokensByKind).toEqual({ uncached: 10, cacheRead: 20, cacheWrite: 0, output: 12, reasoning: 0 });
  });

  test("trend: one point per landed plan in landing order, per done task, null at zero done tasks", () => {
    const planA = withRows("w1", [row({ role: "coder", id: "coder:id-a", cost: 3, rounds: 1 }), row({ role: "reviewer", id: "reviewer:w1", cost: 1 })], {
      plan: "plan-a",
      tasks: [doneTask("a", 100), doneTask("b", 300)],
      runs: [run("coder:id-a", "coder", "id-a", 3)],
    });
    const planB = withRows("w2", [row({ role: "orchestrator", id: "orchestrator:w2", cost: 4 })], { plan: "plan-b", tasks: [{ key: "x", id: "id-x", state: "cancelled", time: 5 }] });
    const landings: PlanLanding[] = [
      { plan: "plan-b", landedAt: "2025-01-03T00:00:00.000Z" },
      { plan: "plan-a", landedAt: "2025-01-02T00:00:00.000Z" },
    ];
    const answer = insightsOf({ scope: "all", waves: [planA, planB], landings, at: AT, ...NO_FACTS });
    expect(answer.trend).toEqual([
      { plan: "plan-a", landedAt: "2025-01-02T00:00:00.000Z", tasks: 2, costPerTask: 2, durationPerTask: 200, cacheShare: null, roundsPerTask: 1 },
      { plan: "plan-b", landedAt: "2025-01-03T00:00:00.000Z", tasks: 0, costPerTask: null, durationPerTask: null, cacheShare: null, roundsPerTask: null },
    ]);
    expect(answer.lanes).toBeNull();
  });

  test("lanes only for scope wave: runs oldest first, ms since the wave began, a live wave's wall time to now", () => {
    const runs = [run("coder:id-a", "coder", "id-a", 1, "2025-01-01T10:10:00.000Z", 60_000), run("orchestrator:w1", "orchestrator", null, 1, "2025-01-01T10:00:00.000Z", null)];
    const live = withRows("w1", [row({ role: "coder", id: "coder:id-a" })], { runs, ended: null, plan: "plan-a" });
    const answer = insightsOf({ scope: "wave", wave: live, at: AT, ...NO_FACTS });
    expect(answer.scope).toEqual({ kind: "wave", wave: "w1", tag: "tag/w1", plan: "plan-a" });
    expect(answer.lanes).toEqual([
      { agent: "orchestrator:w1", role: "orchestrator", name: "orchestrator:w1", startMs: 0, endMs: null },
      { agent: "coder:id-a", role: "coder", name: "coder coder:id-a", startMs: 600_000, endMs: 660_000 },
    ]);
    expect(answer.trend).toBeNull();
    expect(answer.totals.wallMs).toBe(7_200_000);
  });

  test("the run-facts sections: a covered wave gets its figures, an uncovered one null, specifications only in scope all", () => {
    const launch = (at: string, agent: string, role: AgentType, session: string): LaunchFact => ({
      at, agent, role, wave: "w1", plan: "plan-a", model: null, provider: "p", chars: { systemPrompt: 100, brief: 50, map: 30, contracts: 20, other: 0 }, session, tier: null, thinking: null, release: null, parts: [], prices: null, usage: null,
    });
    const facts: RunFacts = {
      ...EMPTY_FACTS,
      coveredWaves: ["w1"],
      launches: [launch("2025-01-01T10:00:00.000Z", "orchestrator:w1", "orchestrator", "s-orch"), launch("2025-01-01T10:20:00.000Z", "coder:id-a", "coder", "s-coder")],
      spans: [
        { wave: "w1", kind: "agent", agent: "orchestrator:w1", startedAt: "2025-01-01T10:00:00.000Z", endedAt: "2025-01-01T10:30:00.000Z" },
        { wave: "w1", kind: "agent", agent: "coder:id-a", startedAt: "2025-01-01T10:20:00.000Z", endedAt: "2025-01-01T10:50:00.000Z" },
      ],
      providerEvents: [{ at: "2025-01-01T10:25:00.000Z", agent: "coder:id-a", role: "coder", wave: "w1", plan: "plan-a", model: null, provider: "p", kind: "stop_reason", message: "overloaded", latencyMs: null }],
      specInputs: [{ plan: "plan-a", at: BEGAN, repo: { sourceFiles: 3, sourceChars: 300, map: { unexplored: 1, stale: 0, check: 0, current: 2 } }, specifications: [{ id: "spec-1", requirements: 2, textChars: 400, estimate: null }] }],
    };
    const rows = [row({ role: "orchestrator", id: "orchestrator:w1", wallMs: 1_800_000, cost: 1 }), row({ role: "coder", id: "coder:id-a", wallMs: 1_800_000, cost: 2, rounds: 1 })];
    const covered = withRows("w1", rows, { plan: "plan-a", specifications: ["spec-1"], tasks: [doneTask("a", 1_800_000)], runs: [run("coder:id-a", "coder", "id-a", 2)] });
    const uncovered = withRows("w2", [row({ role: "coder", id: "coder:id-b", wallMs: 60_000, cost: 3 })], { plan: "plan-a" });
    const waves = [covered, uncovered];
    const failures: ToolFailure[] = [{ at: BEGAN, role: "coder", agent: "s-coder", tool: "bash", action: null, error: "timeout" }];

    const all = insightsOf({ scope: "all", waves, landings: [], at: AT, facts, window: WINDOW, failures });
    expect(all.facts).toEqual({ covered: ["w1"], uncovered: ["w2"] });
    expect(all.runtime.waves.map(({ wave, breakdown }) => [wave, breakdown?.wallMs ?? null])).toEqual([["w1", 3_600_000], ["w2", null]]);
    const parts = all.runtime.total!.parts;
    expect([parts.orchestrating.ms, parts.agents.ms, parts.unaccounted.ms]).toEqual([1_200_000, 1_800_000, 600_000]);
    expect(all.failures).toEqual([{ tool: "bash", failures: 1, byRole: { coder: 1 } }]);
    expect(all.errors!.incidents).toBe(1);
    expect(all.specifications!.map(({ id, waves: served, tasks, rounds, cost }) => ({ id, served, tasks, rounds, cost }))).toEqual([{ id: "spec-1", served: 1, tasks: 1, rounds: 2, cost: 3 }]);
    expect(all.specifications![0].inputs?.requirements).toBe(2);
    expect(all).toMatchObject({
      context: contextOf(waves, facts),
      toolInput: toolInputOf(waves),
      overhead: overheadOf(waves),
      parallelism: parallelismOf(waves, AT),
      waiting: waitingOf(waves),
      errors: errorsOf(waves, facts, "all"),
      specifications: specificationsOf(waves, facts),
    });
    expect(all.context.coder!.launch!.launches).toBe(1);

    const one = insightsOf({ scope: "wave", wave: uncovered, at: AT, facts, window: WINDOW, failures: null });
    expect(one.facts).toEqual({ covered: [], uncovered: ["w2"] });
    expect(one.runtime).toEqual({ waves: [{ wave: "w2", tag: "tag/w2", breakdown: null }], total: null });
    expect([one.errors, one.failures, one.specifications]).toEqual([null, null, null]);
  });

  test("folder waits per role: count, total, median, longest, the peak of the reading folders in use and their latest cap", () => {
    const slotWait = (agent: string, endedAt: string, waitMs: number, folders?: RuntimeSpan["folders"]): RuntimeSpan => ({
      wave: "w1", kind: "slot_wait", agent, startedAt: new Date(Date.parse(endedAt) - waitMs).toISOString(), endedAt, ...(folders === undefined ? {} : { folders }),
    });
    const spans: RuntimeSpan[] = [
      slotWait("reviewer:w1", "2025-01-01T10:30:00.000Z", 9000, { inUse: 3, cap: 20 }),
      slotWait("reviewer:w1", "2025-01-01T10:10:00.000Z", 1000, { inUse: 4, cap: 4 }),
      slotWait("reviewer:w1", "2025-01-01T10:20:00.000Z", 2000),
      slotWait("coder:id-a", "2025-01-01T10:05:00.000Z", 5000),
      slotWait("coder:id-b", "2025-01-01T10:06:00.000Z", 7000),
      { ...slotWait("scout:s1", "2025-01-01T10:07:00.000Z", 1000), kind: "agent" },
      { ...slotWait("architect:p1", "2025-01-01T10:07:00.000Z", 1000), wave: "out-of-scope" },
    ];
    const answer = insightsOf({ scope: "wave", wave: wave("w1"), at: AT, ...NO_FACTS, facts: { ...EMPTY_FACTS, coveredWaves: ["w1"], spans } });
    expect(answer.folderWaits).toEqual({
      reviewer: { waits: 3, totalMs: 12_000, medianMs: 2000, longestMs: 9000, peakInUse: 4, cap: 20 },
      coder: { waits: 2, totalMs: 12_000, medianMs: 6000, longestMs: 7000, peakInUse: null, cap: null },
    });
  });

  test("an empty scope all gives zero counts and null figures", () => {
    const answer = insightsOf({ scope: "all", waves: [], landings: [], at: AT, ...NO_FACTS });
    expect(answer).toMatchObject({ waves: 0, totals: { cost: null, wallMs: null, tasks: 0, cacheShare: null }, tasks: [], roles: {}, taskBox: { durationMs: null, cost: null }, lanes: null, trend: [] });
    expect(answer.estimated).not.toBe("");
  });
});

const testWithWave = useWaveFixture();

describe("split", () => {
  const FIRST_RELEASE = "ab12000000000000000000000000000000000000";
  const SECOND_RELEASE = "ab34000000000000000000000000000000000000";
  const recordLaunch = (at: string, release: string) =>
    recordRunFact({ fact: "launch", at, agent: "coder:a", role: "coder", wave: "w1", plan: null, session: `s-${release}`, model: null, provider: null, tier: null, thinking: null, release, parts: [] });

  testWithWave("takes a unique release prefix or a time; without it the comparison is null", async () => {
    await recordLaunch(BEGAN, FIRST_RELEASE);
    await recordLaunch(AT, SECOND_RELEASE);
    expect((await callAction("insights", { split: "ab3" })).comparison!.split).toEqual({ at: AT, release: SECOND_RELEASE });
    expect((await callAction("insights", { split: "2026-01-08T00:00:00Z" })).comparison!.split).toEqual({ at: "2026-01-08T00:00:00.000Z", release: null });
    expect((await callAction("insights", {})).comparison).toBeNull();
  });

  testWithWave("is refused with wave, for an unknown value and for an ambiguous release prefix", async () => {
    await recordLaunch(BEGAN, FIRST_RELEASE);
    await recordLaunch(AT, SECOND_RELEASE);
    for (const params of [{ split: BEGAN, wave: "w1" }, { split: "yesterday" }, { split: "2026-13-45" }, { split: "ab" }]) {
      await expect(callAction("insights", params)).rejects.toMatchObject({ code: "invalid" });
    }
  });
});

testWithWave("a wave's measures read its merge, its waits and its reviews from its log", async () => {
  await waveRepo();
  const { createdAt } = (await readWave(WAVE())).fold;
  const at = (minute: number) => new Date(Date.parse(createdAt) + minute * 60_000).toISOString();
  await appendWaveEvent(WAVE(), { at: at(10), kind: "stage", stage: "building", reason: null, built: true });
  await appendWaveEvent(WAVE(), { at: at(40), kind: "stage", stage: "reviewing", reason: null });
  const review = { round: 1, sessionId: null, agent: { tier: "big" as const, model: "p/big", thinking: null }, verdict: "approved" as const, status: "ok", findings: [], usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, cost: 2 }, wallMs: 60_000 };
  await appendWaveEvent(WAVE(), { at: at(41), kind: "review", scope: "whole", ...review });
  await appendWaveEvent(WAVE(), { at: at(50), kind: "merge", from: "a", to: "b" });
  await appendWaveEvent(WAVE(), { at: at(50), kind: "stage", stage: "merged", reason: null });

  const [measures] = (await callAction("insights", { wave: WAVE() })).measures!;
  expect(measures).toMatchObject({ mergedAt: at(50), queuedMs: 0, mergeHoldMs: 30 * 60_000, reviews: [{ scope: "whole", count: 1, cost: 2, ms: 60_000 }] });
});

describe("the machine section's window", () => {
  const windowOf = async (params: { wave?: string; from?: string; to?: string }) => {
    const { at, machine } = await callAction("insights", params);
    return { at, window: { from: machine.from, to: machine.to } };
  };

  testWithWave("is a live wave's start to now, an ended wave's start to its end", async () => {
    await waveRepo();
    const { createdAt } = (await readWave(WAVE())).fold;
    const live = await windowOf({ wave: WAVE() });
    expect(live.window).toEqual({ from: createdAt, to: live.at });

    await appendWaveEvent(WAVE(), { kind: "stage", stage: "merged", reason: null });
    await recordWaveKept(WAVE());
    const { began, ended } = (await readWave(WAVE())).fold.kept!;
    expect((await windowOf({ wave: WAVE() })).window).toEqual({ from: began, to: ended });
  });

  testWithWave("is the 7 days up to now over all waves, or up to the given end", async () => {
    const { at, window } = await windowOf({});
    expect(window.to).toBe(at);
    expect(Date.parse(window.to) - Date.parse(window.from)).toBe(7 * 86_400_000);
    expect((await windowOf({ to: "2026-01-08T00:00:00Z" })).window).toEqual({ from: "2026-01-01T00:00:00.000Z", to: "2026-01-08T00:00:00.000Z" });
  });

  testWithWave("is the given one, refused when it is no time or ends before it starts", async () => {
    const given = { from: "2026-01-01T00:00:00.000Z", to: "2026-01-02T00:00:00.000Z" };
    expect((await windowOf(given)).window).toEqual(given);
    await expect(callAction("insights", { from: "yesterday" })).rejects.toMatchObject({ code: "invalid" });
    await expect(callAction("insights", { from: given.to, to: given.from })).rejects.toMatchObject({ code: "invalid" });
  });
});
