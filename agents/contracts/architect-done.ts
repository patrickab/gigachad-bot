/** What the architect ends its turn with: its decisions, per specification of the plan the contracts it provides and consumes, and the plan's commit message. */
import { arr, obj, opt, str, type Static } from "harness-bridge/schema";
import { LANDING_COMMIT } from "./commit-message.ts";
import type { AgentContract } from "./contract.ts";
import { decision } from "./shapes.ts";

const CONTRACT_NAMES = arr(str(), { description: "Names of contracts the plan's store holds: write a missing one with contract_write first" });

const ARCHITECT_DONE_SCHEMA = obj({
  decisions: arr(decision, {
    minItems: 1,
    description:
      "Your decisions, each with the reason a later reader needs not to undo it. Among them each link you set or removed, " +
      "and each link a goal of another plan needs or should drop, which is not yours to change",
  }),
  specifications: arr(obj({ specification: str({ description: "The specification's id (`specification-<n>`)" }), provides: CONTRACT_NAMES, consumes: CONTRACT_NAMES }), {
    description: "Every specification of the plan, with the names of the contracts it provides and consumes",
  }),
  commit: opt(LANDING_COMMIT),
});

export type ArchitectDone = Static<typeof ARCHITECT_DONE_SCHEMA>;

export const ARCHITECT_DONE: AgentContract<ArchitectDone> = {
  name: "architect_done",
  description: "Hand over the result of your architecture. Call it once the links and contracts are set, as the last thing you do.",
  schema: ARCHITECT_DONE_SCHEMA,
};
