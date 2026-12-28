/** The `measures` and `comparison` sections of the `insights` answer (`insights-comparison.ts`) over fixture waves and run facts. */
import { describe, expect, test } from "bun:test";
import type { AgentType, ReviewScope, WaveMeasures, WaveTableRow } from "../answers.ts";
import type { LaunchFact, OrchestratorTurnFact, RunFacts } from "../base/run-facts.ts";
import { comparisonOf, measuresOf } from "./insights-comparison.ts";
import type { InsightWave } from "./insights.ts";

const MINUTE = 60_000;
const at = (minute: number): string => new Date(Date.parse("2025-01-01T10:00:00.000Z") + minute * MINUTE).toISOString();
const NOW = at(100);
const usage = (cost: number) => ({ input: 0, output: 0, cacheRead: 0, cacheWrite: 0, cost });

function facts(parts: Partial<RunFacts> = {}): RunFacts {
  return { coveredWaves: [], launches: [], spans: [], gates: [], providerEvents: [], specInputs: [], merges: [], waves: [], contextChanges: [], orchestratorTurns: [], handOvers: [], commands: [], agentReadings: [], machineSamples: [], ...parts };
}

function row(role: AgentType, cost: number | null, model: string | null = null): WaveTableRow {
  return { role, name: role, id: `${role}:a`, tier: null, model, figures: null, wallMs: null, cost };
}

function wave(id: string, rows: WaveTableRow[], parts: Partial<InsightWave> = {}): InsightWave {
  const table: InsightWave["table"] = { wave: id, tag: `tag/${id}`, plan: "plan", at: NOW, rows, byRole: {}, flow: { coders: null, longestChain: null, idleMs: 0 }, estimated: "note" };
  return { id, tag: `tag/${id}`, plan: "plan", began: at(0), ended: null, table, runs: [], tasks: [], titles: {}, specifications: [], mergedAt: null, queued: { ms: 0, since: null }, mergeHold: { ms: 0, since: null }, reviews: [], rests: { phases: [], questions: [], isAtRest: true }, ...parts };
}

function launch(waveId: string, minute: number, role: AgentType, release: string | null, model: string | null = null): LaunchFact {
  return { at: at(minute), agent: `${role}:a`, role, wave: waveId, plan: "plan", model, provider: "p", chars: { systemPrompt: 0, brief: 0, map: 0, contracts: 0, other: 0 }, session: "s", tier: null, thinking: null, release, parts: [], prices: null, usage: null };
}

function turn(waveId: string, reason: OrchestratorTurnFact["reason"], cost: number | null, acted: boolean | null): OrchestratorTurnFact {
  return { at: at(1), endedAt: at(2), wave: waveId, plan: "plan", session: "s", reason, outcome: "settled", usage: cost === null ? null : usage(cost), acted };
}

const review = (scope: ReviewScope | undefined, cost: number) => ({ scope, usage: usage(cost), wallMs: MINUTE });

describe("measuresOf", () => {
  test("a merged wave with every record", () => {
    const merged = wave("w1", [row("orchestrator", 3), row("reviewer", 2), row("coder", 4, "p/big"), row("scout", 1, "p/tiny")], {
      ended: at(61),
      mergedAt: at(60),
      queued: { ms: 5 * MINUTE, since: null },
      mergeHold: { ms: 20 * MINUTE, since: null },
      reviews: [review("whole", 1), review("since_approval", 0.5), review("whole", 0.5)],
    });
    const recorded = facts({
      // Out of order, and a scout before the orchestrator: the start is the orchestrator's first launch.
      launches: [launch("w1", 30, "coder", "bbb", "small"), launch("w1", 10, "orchestrator", "aaa"), launch("w1", 8, "scout", "aaa"), launch("other", 0, "coder", "zzz", "other")],
      orchestratorTurns: [turn("w1", "pool_message", 0.5, false), turn("w1", "started", 1, true), turn("w1", "pool_message", 0.25, true), turn("w1", "changelog", null, null), turn("other", "started", 9, true)],
    });

    expect(measuresOf([merged], recorded, NOW)).toEqual([
      {
        wave: "w1", tag: "tag/w1", plan: "plan",
        release: "aaa", releases: ["aaa", "bbb"], coderModels: ["p/big", "p/small"],
        startedAt: at(10), mergedAt: at(60),
        startToMergeMs: 50 * MINUTE, queuedMs: 5 * MINUTE, mergeHoldMs: 20 * MINUTE, workMs: 30 * MINUTE,
        cost: 10, orchestratorCost: 3, reviewCost: 2,
        wakeUps: [
          { reason: "started", count: 1, acted: 1, cost: 1 },
          { reason: "pool_message", count: 2, acted: 1, cost: 0.75 },
          { reason: "changelog", count: 1, acted: 0, cost: null },
        ],
        reviews: [
          { scope: "since_approval", count: 1, cost: 0.5, ms: MINUTE },
          { scope: "whole", count: 2, cost: 1.5, ms: 2 * MINUTE },
        ],
      },
    ]);
  });

  test("a wave from before the records: its start from its runs, wake-ups and release unknown, reviews without a scope", () => {
    const runs = [
      { id: "scout:a", type: "scout" as const, task: null, started: at(1), time: null, usage: null },
      { id: "orchestrator:w1", type: "orchestrator" as const, task: null, started: at(2), time: null, usage: null },
    ];
    const old = wave("w1", [row("orchestrator", null), row("coder", 4, "p/big")], { ended: at(62), mergedAt: at(62), runs, reviews: [review(undefined, 1)] });

    expect(measuresOf([old], facts(), NOW)[0]).toMatchObject({
      release: null, releases: [], coderModels: ["p/big"], startedAt: at(2), startToMergeMs: 60 * MINUTE, workMs: 60 * MINUTE,
      cost: 4, orchestratorCost: null, reviewCost: 0, wakeUps: null, reviews: [{ scope: "unknown", count: 1, cost: 1, ms: MINUTE }],
    });
  });

  test.each([
    ["still runs: to now", null, 70],
    ["ended without a merge: to its end", at(50), 20],
  ])("a wave not merged has no time to its merge; an open wait counts when it %s", (_, ended, waitedMinutes) => {
    const open = wave("w1", [], { ended, queued: { ms: MINUTE, since: at(30) }, mergeHold: { ms: 2 * MINUTE, since: at(30) } });
    const [measures] = measuresOf([open], facts({ launches: [launch("w1", 10, "coder", "aaa")] }), NOW);
    expect(measures).toMatchObject({ startedAt: at(10), mergedAt: null, startToMergeMs: null, workMs: null, queuedMs: (1 + waitedMinutes) * MINUTE, mergeHoldMs: (2 + waitedMinutes) * MINUTE });
  });
});

describe("comparisonOf", () => {
  function measured(id: string, parts: Partial<WaveMeasures>): WaveMeasures {
    return { wave: id, tag: id, plan: "", release: null, releases: [], coderModels: ["p/big"], startedAt: at(0), mergedAt: at(10), startToMergeMs: 10 * MINUTE, queuedMs: 0, mergeHoldMs: 0, workMs: 10 * MINUTE, cost: 1, orchestratorCost: 1, reviewCost: 1, wakeUps: null, reviews: [], ...parts };
  }
  const waveCounts = ({ before, after, leftOut }: ReturnType<typeof comparisonOf>) => ({ before: before[0]!.waves, after: after[0]!.waves, leftOut });

  test("by time: merged before it, started at or after it, on both sides or without a known start left out, not merged ignored", () => {
    const measures = [
      measured("before", { mergedAt: at(29) }),
      measured("both", { startedAt: at(29), mergedAt: at(40) }),
      measured("no start", { startedAt: null, mergedAt: at(40) }),
      measured("after", { startedAt: at(30), mergedAt: at(40) }),
      measured("running", { startedAt: at(35), mergedAt: null }),
    ];
    const comparison = comparisonOf(measures, facts(), at(30));
    expect(comparison.split).toEqual({ at: at(30), release: null });
    expect(waveCounts(comparison)).toEqual({ before: 1, after: 1, leftOut: ["both", "no start"] });
  });

  test("by release: ordered by first launch, a wave on both sides or without a known release left out", () => {
    // By name the order would be the reverse.
    const launches = [launch("x", 20, "coder", "bbb"), launch("x", 30, "coder", "aaa"), launch("x", 10, "coder", "ccc"), launch("x", 5, "coder", null)];
    const measures = [
      measured("before", { releases: ["ccc"] }),
      measured("asked", { releases: ["bbb"] }),
      measured("later", { releases: ["bbb", "aaa"] }),
      measured("both", { releases: ["ccc", "aaa"] }),
      measured("unknown", { releases: [] }),
    ];
    const comparison = comparisonOf(measures, facts({ launches }), "b");
    expect(comparison.split).toEqual({ at: at(20), release: "bbb" });
    expect(waveCounts(comparison)).toEqual({ before: 1, after: 2, leftOut: ["both", "unknown"] });
  });

  test("one group of all waves, then one per set of coder models; unknown figures are left out of a box", () => {
    const wakeUps = [{ reason: "started" as const, count: 1, acted: 1, cost: 2 }];
    const measures = [
      measured("w1", { coderModels: ["p/big", "p/small"], cost: 1, wakeUps }),
      measured("w2", { coderModels: ["p/big"], cost: 3, wakeUps, reviews: [{ scope: "whole", count: 1, cost: 1, ms: 5 }] }),
      measured("w3", { coderModels: ["p/big"], cost: null, reviews: [{ scope: "whole", count: 2, cost: 1, ms: 5 }] }),
    ];
    const { before } = comparisonOf(measures, facts(), at(30));
    expect(before.map(({ coderModels, waves, cost }) => [coderModels, waves, cost?.median, cost?.n])).toEqual([
      [null, 3, 2, 2],
      [["p/big"], 2, 3, 1],
      [["p/big", "p/small"], 1, 1, 1],
    ]);
    expect(before[0]).toMatchObject({ wakeUps: { waves: 2, byReason: [{ reason: "started", count: 2, acted: 2, cost: 4 }] }, reviews: [{ scope: "whole", count: 3, cost: 2, ms: 10 }] });
  });

  test("an empty side holds the group of all waves alone, its figures null", () => {
    const { after } = comparisonOf([measured("w1", {})], facts(), at(30));
    expect(after).toEqual([{ coderModels: null, waves: 0, startToMergeMs: null, workMs: null, queuedMs: null, mergeHoldMs: null, cost: null, orchestratorCost: null, reviewCost: null, wakeUps: null, reviews: [] }]);
  });
});
