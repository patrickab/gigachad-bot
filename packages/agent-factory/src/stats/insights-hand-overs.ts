/** The `handOvers` section of `insights`: the recorded hand-over turns of a scope counted per role and path (contract hand-over-figures). Pure. */
import type { AgentType, HandOverCounts, Insights } from "../answers.ts";
import type { HandOverFact, RunFacts } from "../base/run-facts.ts";

/** The counts of the scope's turns; a turn of an agent that works for no wave belongs to the scope of all waves alone. */
export function handOversOf(waves: readonly { id: string }[], facts: RunFacts, scope: "all" | "wave"): NonNullable<Insights["handOvers"]> {
  const scopeWaves = new Set(waves.map((wave) => wave.id));
  const isInScope = ({ wave }: HandOverFact) => (wave === null ? scope === "all" : scopeWaves.has(wave));
  const turnsByRole = Map.groupBy(facts.handOvers.filter(isInScope), (turn): AgentType => turn.role);
  return Object.fromEntries([...turnsByRole].map(([role, turns]) => [role, { text: countsOf(turns, "text"), tool: countsOf(turns, "tool") }]));
}

/** Null without a turn of `path`. */
function countsOf(roleTurns: readonly HandOverFact[], path: HandOverFact["path"]): HandOverCounts | null {
  const turns = roleTurns.filter((turn) => turn.path === path);
  if (turns.length === 0) return null;
  const isFailed = ({ expect, outcome }: HandOverFact) => expect === "required" && outcome !== "accepted";
  return {
    expected: turns.length,
    accepted: turns.filter((turn) => turn.outcome === "accepted").length,
    missing: turns.filter((turn) => turn.wasMissing).length,
    malformed: turns.reduce((sum, turn) => sum + turn.malformed, 0),
    refused: turns.reduce((sum, turn) => sum + turn.refused, 0),
    failed: turns.filter(isFailed).length,
  };
}
