/**
 * What the architect ends its turn with: its decisions, per specification of the plan the contracts it provides and
 * consumes and what its orchestrator reads, the plan's commit message, and what it leaves to others: proposals and
 * goals that contradict each other.
 */
import { arr, obj, opt, str, type Static } from "harness-bridge/schema";
import { LANDING_COMMIT } from "./commit-message.ts";
import type { AgentContract } from "./contract.ts";
import { decision, readEntry } from "./shapes.ts";

const CONTRACT_NAMES = arr(str(), { description: "Names of contracts the plan's store holds: write a missing one with contract_write first" });

const GOAL_READS = arr(readEntry, {
  description:
    "What the goal's orchestrator starts with: the folders and files it needs to plan the goal, not everything the goal touches. Each path once, none blank; a path that does not exist yet is accepted and counts as new",
});

const ARCHITECT_DONE_SCHEMA = obj({
  decisions: arr(decision, {
    minItems: 1,
    description: "Your decisions, each with the reason a later reader needs not to undo it. Among them each link you set or removed, also those of other plans' goals",
  }),
  specifications: arr(obj({ specification: str({ description: "The specification's id (`specification-<n>`)" }), provides: CONTRACT_NAMES, consumes: CONTRACT_NAMES, reads: opt(GOAL_READS) }), {
    description: "Every specification of the plan, with the names of the contracts it provides and consumes",
  }),
  commit: opt(LANDING_COMMIT),
  proposals: opt(arr(str(), { description: "What you may not do yourself, such as the split or the move of a goal or a change of a started goal's links, one sentence each" })),
  goal_conflicts: opt(
    arr(
      obj({
        goals: arr(str(), { description: "The ids of the specifications; each one must be a specification of the repository's brainstorm" }),
        conflict: str({ description: "What contradicts, for the owner who settles it" }),
      }),
      { description: "Goals that contradict each other, also of other plans, which only the owner can settle: one entry per pair" },
    ),
  ),
});

export type ArchitectDone = Static<typeof ARCHITECT_DONE_SCHEMA>;

export const ARCHITECT_DONE: AgentContract<ArchitectDone> = {
  name: "architect_done",
  description: "Hand over the result of your architecture. Call it once the links and contracts are set, as the last thing you do.",
  schema: ARCHITECT_DONE_SCHEMA,
};
