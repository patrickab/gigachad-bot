/**
 * What `architect_done` takes and does: the architect's answer format, and `recordArchitecture`, which the
 * architect's runner runs for a thread's handoff.
 */
import { arr, obj, str, type Static } from "harness-bridge/schema";
import type { SpecificationContracts } from "../answers.ts";
import { FactoryError } from "../base/util.ts";
import { contractKind, type WaveDecision } from "../wave/contracts.ts";
import { DECISION, decisionEntries } from "../wave/orchestration-closing.ts";

export const ARCHITECT_DONE_TOOL = "architect_done";
const CONTRACT_NAMES = arr(str());

export const ARCHITECT_DONE_PARAMS = obj({
  decisions: arr(DECISION, { minItems: 1, description: "Your decisions, each with the reason a later reader needs not to undo it" }),
  specifications: arr(obj({ specification: str(), provides: CONTRACT_NAMES, consumes: CONTRACT_NAMES }), {
    description: "Per specification: its id (`specification-<n>`) and the names of the contracts it provides and consumes",
  }),
});
export type ArchitectDoneParams = Static<typeof ARCHITECT_DONE_PARAMS>;

/** `architect_done`'s effect: checks the decisions and that the plan's store `store` holds every contract named. */
export async function recordArchitecture(store: string, params: ArchitectDoneParams): Promise<{ decisions: WaveDecision[]; specifications: SpecificationContracts[] }> {
  const decisions = decisionEntries(params.decisions, ARCHITECT_DONE_TOOL);
  for (const { provides, consumes } of params.specifications) {
    for (const name of [...provides, ...consumes]) {
      if ((await contractKind(store, name)) === null) throw new FactoryError("invalid", `${ARCHITECT_DONE_TOOL}: the store ${store} has no contract ${name}; write it with contract_write first`);
    }
  }
  return { decisions, specifications: params.specifications };
}
