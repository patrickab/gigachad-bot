/** The counts of recorded hand-overs per role and path. */
import { expect, test } from "bun:test";
import type { HandOverFact, RunFacts } from "../base/run-facts.ts";
import { handOversOf } from "./insights-hand-overs.ts";

const WAVE = "wave-1";

function turn(overrides: Partial<HandOverFact>): HandOverFact {
  return { at: "2025-01-02T10:00:00.000Z", agent: "a", role: "reviewer", wave: WAVE, plan: null, session: "s", path: "tool", expect: "required", outcome: "accepted", wasMissing: false, malformed: 0, refused: 0, ...overrides };
}

const FACTS: RunFacts = {
  coveredWaves: [], launches: [], spans: [], gates: [], providerEvents: [], specInputs: [], merges: [], waves: [], contextChanges: [], orchestratorTurns: [], commands: [], agentReadings: [], machineSamples: [],
  handOvers: [
    turn({ wasMissing: true }),
    turn({ outcome: "refused", malformed: 2, refused: 1 }),
    turn({ role: "orchestrator", expect: "optional", outcome: "missing" }),
    turn({ path: "text", malformed: 1 }),
    turn({ role: "planner", wave: null }),
    turn({ role: "scout", wave: "wave-outside-scope" }),
  ],
};

const counts = (expected: number, accepted: number, missing: number, malformed: number, refused: number, failed: number) => ({ expected, accepted, missing, malformed, refused, failed });
const WAVE_COUNTS = {
  reviewer: { tool: counts(2, 1, 1, 2, 1, 1), text: counts(1, 1, 0, 1, 0, 0) },
  orchestrator: { tool: counts(1, 0, 0, 0, 0, 0), text: null },
};

test("recorded turns of both paths are counted per role", () => {
  expect(handOversOf([{ id: WAVE }], FACTS, "wave")).toStrictEqual(WAVE_COUNTS);
});

test("an agent of no wave counts in the scope of all waves alone", () => {
  expect(handOversOf([{ id: WAVE }], FACTS, "all")).toStrictEqual({ ...WAVE_COUNTS, planner: { tool: counts(1, 1, 0, 0, 0, 0), text: null } });
});
