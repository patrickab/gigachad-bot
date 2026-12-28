/** The `standstills` section (`insights-standstills.ts`) over waves given by their events, spans and gates. */
import { describe, expect, test } from "bun:test";
import type { StandstillFigure, WaveDeclaration } from "../answers.ts";
import type { GateFact, RunFacts, RuntimeSpan } from "../base/run-facts.ts";
import { gateProofWaitDetail, type WaveEvent } from "../wave/wave-record.ts";
import { declaration } from "../wave/wave-test-kit.ts";
import type { InsightWave } from "./insights.ts";
import { restsOf, standstillsOf } from "./insights-standstills.ts";

const MINUTE = 60_000;
/** A Sunday, so the next day begins another week. */
const START_MS = Date.parse("2026-01-04T10:00:00.000Z");
const TASK = "11111111-1111-4222-8333-944445555666";

const at = (minutes: number): string => new Date(START_MS + minutes * MINUTE).toISOString();

type WaveCase = {
  events?: WaveEvent[];
  /** `[from, to]` of an agent's spans, in minutes; the coder's unless named. */
  spans?: [number, number, string?][];
  /** `[queued, ended]`. */
  gates?: [number, number][];
  /** null: it is live, at minute 60. */
  ended?: number | null;
  isAtRest?: boolean;
  declared?: Partial<WaveDeclaration>;
};

const span = (wave: string, from: number, to: number, agent = `coder:${TASK}`): RuntimeSpan => ({ wave, kind: "agent", agent, startedAt: at(from), endedAt: at(to) });
const gate = (wave: string, queued: number, ended: number): GateFact => ({
  kind: "task", wave, plan: "p", task: null, queuedAt: at(queued), startedAt: at(ended - 1), endedAt: at(ended), steps: [], passed: true, tests: null, flaky: [],
});

function waveOf(id: string, { events = [], ended = 60, isAtRest = true, declared = {} }: WaveCase): InsightWave {
  const table = { wave: id, tag: id, plan: "p", at: at(0), rows: [], byRole: {}, flow: { coders: null, longestChain: null, idleMs: 0 }, estimated: "" };
  const file = { declaration: declaration(id, { createdAt: at(0), ...declared }), events };
  return {
    id, tag: id, plan: "p", began: at(0), ended: ended === null ? null : at(ended), table, runs: [], tasks: [], titles: {}, specifications: [], mergedAt: null,
    queued: { ms: 0, since: null }, mergeHold: { ms: 0, since: null }, reviews: [], rests: restsOf(file, isAtRest),
  };
}

function factsOf(coveredWaves: string[], spans: RuntimeSpan[], gates: GateFact[]): RunFacts {
  return { coveredWaves, spans, gates, launches: [], providerEvents: [], specInputs: [], merges: [], waves: [], contextChanges: [], orchestratorTurns: [], handOvers: [], commands: [], agentReadings: [], machineSamples: [] };
}

/** `[cause, count, minutes]` of the one wave's figures. */
function standstillsOfCase(given: WaveCase): [StandstillFigure["cause"], number, number][] {
  const spans = (given.spans ?? []).map(([from, to, agent]) => span("w", from, to, agent));
  const gates = (given.gates ?? []).map(([queued, ended]) => gate("w", queued, ended));
  const { figures } = standstillsOf([waveOf("w", given)], factsOf(["w"], spans, gates), at(60));
  return figures.map(({ cause, count, ms }) => [cause, count, ms / MINUTE]);
}

const stage = (minutes: number, event: Partial<Extract<WaveEvent, { kind: "stage" }>>): WaveEvent => ({ at: at(minutes), kind: "stage", stage: "building", reason: null, ...event });
const question = (minutes: number, fields: { taskId?: string; message?: string } = {}): WaveEvent => ({ at: at(minutes), kind: "note", by: "orchestrator", taskId: null, text: "Which?", ...fields });

describe("standstillsOf", () => {
  test.each<[string, WaveCase, [StandstillFigure["cause"], number, number][]]>([
    ["a stretch just under 5 minutes is none", { spans: [[0, 20], [24.99, 60]] }, []],
    ["one of 5 minutes is", { spans: [[0, 20], [25, 60]] }, [["unrecorded", 1, 5]]],
    ["a gate counts from its queueing on", { spans: [[0, 20], [40, 60]], gates: [[24, 40]] }, []],
    ["overlapping work leaves only the time without any", { spans: [[0, 30], [10, 20], [40, 60]] }, [["unrecorded", 1, 10]]],
    ["building takes the cause its runner recorded just after the last work", { spans: [[0, 20], [50, 60]], events: [stage(20.1, { standstill: "task_stopped" })] }, [["task_stopped", 1, 30]]],
    ["a block just after the last work gives its reason", { spans: [[0, 20]], events: [stage(20.1, { stage: "blocked", reason: "gates" })] }, [["gates", 1, 40]]],
    ["a block after an hour of review counts from the block on", { spans: [[0, 10]], events: [stage(10, { stage: "reviewing" }), stage(40, { stage: "blocked", reason: "review_failed" })] }, [["review_failed", 1, 20]]],
    ["orchestrating has no recorded cause", { spans: [[30, 60]], declared: { goal: "Build it" } }, [["unrecorded", 1, 30]]],
    ["none while queued", { spans: [[40, 60]], events: [{ at: at(38), kind: "start", base: "c" }], declared: { isQueued: true } }, []],
    ["none while held for another wave's merge", { spans: [[0, 20]], events: [stage(20.1, { built: true })] }, []],
    ["none while the tasks wait for the gate proof of the base", { spans: [[0, 20], [30, 60]], events: [stage(20, { detail: gateProofWaitDetail("abcd1234", "main") })] }, []],
    ["the wait for a gate proof ends with the first work, also with no later stage event", { spans: [[10, 20]], events: [stage(0, { detail: gateProofWaitDetail("abcd1234", "main") })], ended: 80 }, [["unrecorded", 1, 60]]],
    ["an orchestrator's turn does not end the wait for a gate proof", { spans: [[0, 20], [21, 25, "orchestrator:w"], [40, 60]], events: [stage(20, { detail: gateProofWaitDetail("abcd1234", "main") })] }, []],
    ["none in review or merging", { spans: [[0, 20]], events: [stage(20, { stage: "reviewing" }), stage(40, { stage: "merging" })] }, []],
    ["none while the orchestrator's question is open, then from its answer on", { spans: [[0, 20]], events: [question(19, { message: "q" }), { at: at(50), kind: "answered", question: "q" }] }, [["unrecorded", 1, 10]]],
    ["a question answered before it was recorded is not open", { spans: [[0, 20]], events: [{ at: at(18), kind: "answered", question: "q" }, question(19, { message: "q" })] }, [["unrecorded", 1, 40]]],
    ["none while a coder's passed-on question is open, until that coder works again", { spans: [[0, 20], [40, 45]], events: [question(19, { taskId: TASK })] }, [["unrecorded", 1, 15]]],
    ["a live wave at rest is measured until now", { spans: [[0, 20]], ended: null }, [["unrecorded", 1, 40]]],
    ["a live wave at work: its last stretch is not known yet", { spans: [[0, 20], [30, 40]], ended: null, isAtRest: false }, [["unrecorded", 1, 10]]],
  ])("%s", (_, given, expected) => {
    expect(standstillsOfCase(given)).toEqual(expected);
  });

  test("sums per plan, week and cause, the longest first; a wave without facts is only counted", () => {
    const nextDay = 24 * 60;
    const live = { ended: nextDay + 60 };
    const waves = [waveOf("a", live), waveOf("b", live), waveOf("uncovered", {})];
    const spans = [span("a", 0, 20), span("a", 30, nextDay), span("a", nextDay + 20, nextDay + 60), span("b", 6, nextDay + 60)];
    expect(standstillsOf(waves, factsOf(["a", "b"], spans, []), at(nextDay + 60))).toEqual({
      coveredWaves: 2,
      uncoveredWaves: 1,
      figures: [
        { plan: "p", week: "2026-01-05", cause: "unrecorded", count: 1, ms: 20 * MINUTE },
        { plan: "p", week: "2025-12-29", cause: "unrecorded", count: 2, ms: 16 * MINUTE },
      ],
    });
  });
});
