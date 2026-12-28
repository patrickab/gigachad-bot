/** What the planner ends its run with: what it did about the links between open plans, for the session that asked and the owner. */
import { arr, obj, str, type Static } from "harness-bridge/schema";
import type { AgentContract } from "./contract.ts";

const PLANNER_DONE_SCHEMA = obj({
  summary: str({ description: "What you changed and why, or why nothing" }),
  proposals: arr(str(), { description: "What you did not or may not do yourself, such as the split of a goal, one sentence each" }),
  goal_conflicts: arr(
    obj({
      goals: arr(str(), { description: "The ids of the specifications; each one must be a specification of the repository's brainstorm" }),
      conflict: str({ description: "What contradicts, for the owner who settles it" }),
    }),
    { description: "Goals that contradict each other, which only the owner can settle: one entry per pair" },
  ),
});

export type PlannerDone = Static<typeof PLANNER_DONE_SCHEMA>;

export const PLANNER_DONE: AgentContract<PlannerDone> = {
  name: "planner_done",
  description: "Hand over the result of your planning run. Call it once the links are set, as the last thing you do.",
  schema: PLANNER_DONE_SCHEMA,
};
