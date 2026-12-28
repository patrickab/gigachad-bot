/** What a wave's orchestrator closes a turn with: what the wave builds, the decisions that changed and what the owner meets. */
import { arr, bool, obj, opt, str, type Static } from "harness-bridge/schema";
import type { AgentContract } from "./contract.ts";
import { AUDIENCE_ENTRY, KEYED_DECISION } from "./shapes.ts";

const entries = (description: string, options: { maxItems?: number } = {}) =>
  opt(arr(AUDIENCE_ENTRY, { ...options, description: `${description}; each {text, audience}` }));

const ORCHESTRATION_DONE_SCHEMA = obj({
  summary: str({ description: "What the wave builds and why, short" }),
  plan_complete: bool({ description: "true: the wave needs no further task as far as you know, so a handoff that leaves nothing open wakes you no more; false: you add tasks after a coder's handoff" }),
  decisions: arr(KEYED_DECISION, {
    description: "Your first closing: every decision of the wave. A later one: only the new ones and the changed ones (whole, under their key); those you do not mention still hold. Each with the reason a later reader needs not to undo it",
  }),
  withdrawn: opt(arr(str(), { description: "Keys of the decisions that no longer hold" })),
  deviations: entries("Each requirement not met or met differently, with its reason"),
  owner_changes: entries("What the owner sees or does differently and how to try it, one line each"),
  breaking: opt(arr(str(), { description: "Removed or renamed actions, fields, events, stored formats" })),
  follow_ups: entries("Work the goal leaves for later", { maxItems: 2 }),
  limits: entries("Limits and risks the owner meets in use"),
});

export type OrchestrationDone = Static<typeof ORCHESTRATION_DONE_SCHEMA>;

export const ORCHESTRATION_DONE: AgentContract<OrchestrationDone> = {
  name: "orchestration_done",
  description: "Hand over the closing of your turn on the wave. Call it once the wave's contracts and tasks stand as you want them, as the last thing you do.",
  schema: ORCHESTRATION_DONE_SCHEMA,
};
