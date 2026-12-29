/**
 * Builders for the tests of the `insights` sections: `insightWave`, `runFacts` and `launchFact` answer an empty value,
 * and a test names only the fields its case is about; `NO_CHARS` is the context sizes of an empty launch.
 */
import type { ContextPartKind } from "../answers.ts";
import type { LaunchFact, RunFacts } from "../base/run-facts.ts";
import { EMPTY_TABLE } from "../views/view-fixtures.ts";
import type { InsightWave } from "./insights.ts";

const BEGAN = "2025-01-01T10:00:00.000Z";

export const NO_CHARS: Record<ContextPartKind, number> = { systemPrompt: 0, brief: 0, map: 0, contracts: 0, other: 0 };

/** A running wave of no plan, without agents or tasks, tagged `tag/<id>`. */
export function insightWave(id: string, parts: Partial<InsightWave> = {}): InsightWave {
  return {
    id, tag: `tag/${id}`, plan: "", began: BEGAN, ended: null, table: EMPTY_TABLE, runs: [], tasks: [], titles: {}, specifications: [],
    mergedAt: null, queued: { ms: 0, since: null }, mergeHold: { ms: 0, since: null }, reviews: [], rests: { phases: [], questions: [], isAtRest: true },
    ...parts,
  };
}

export function runFacts(parts: Partial<RunFacts> = {}): RunFacts {
  return {
    coveredWaves: [], launches: [], spans: [], gates: [], providerEvents: [], specInputs: [], waves: [], contextChanges: [],
    orchestratorTurns: [], handOvers: [], commands: [], agentReadings: [], machineSamples: [],
    ...parts,
  };
}

/** A coder's launch for no wave or plan, its model, release and usage unknown. */
export function launchFact(parts: Partial<LaunchFact> = {}): LaunchFact {
  return {
    at: BEGAN, agent: "coder:a", role: "coder", wave: null, plan: null, model: null, provider: null, chars: NO_CHARS, session: "s",
    tier: null, thinking: null, release: null, parts: [], prices: null, usage: null,
    ...parts,
  };
}
