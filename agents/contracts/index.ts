/**
 * The contracts agents hand over their results with, each defined once: TypeScript type, JSON Schema and tool come from it.
 * Consumes `harness-bridge/schema` alone, so that every part of the repository can depend on it.
 */
import type { AgentContract } from "./contract.ts";
import { PLANNER_DONE } from "./planner-done.ts";
import { SUBMIT_VERDICT } from "./submit-verdict.ts";

export { checkWritten, readStored, type AgentContract } from "./contract.ts";
export { PLANNER_DONE, type PlannerDone } from "./planner-done.ts";
export { SUBMIT_VERDICT, type SubmitVerdict } from "./submit-verdict.ts";

/** All contracts by name; a retired one stays while a thread may still hold it. */
export const AGENT_CONTRACTS: { readonly [name: string]: AgentContract<unknown> } = {
  [PLANNER_DONE.name]: PLANNER_DONE,
  [SUBMIT_VERDICT.name]: SUBMIT_VERDICT,
};
