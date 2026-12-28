/**
 * The contracts agents hand over their results with, each defined once: TypeScript type, JSON Schema and tool come from it.
 * Consumes `harness-bridge/schema` alone, so that every part of the repository can depend on it.
 */
import type { AgentContract } from "./contract.ts";
import { ORCHESTRATION_DONE } from "./orchestration-done.ts";
import { PLANNER_DONE } from "./planner-done.ts";
import { WAVE_CHANGELOG } from "./wave-changelog.ts";

export { checkWritten, readStored, type AgentContract } from "./contract.ts";
export { ORCHESTRATION_DONE, type OrchestrationDone } from "./orchestration-done.ts";
export { PLANNER_DONE, type PlannerDone } from "./planner-done.ts";
export { AUDIENCES } from "./shapes.ts";
export { WAVE_CHANGELOG, type WaveChangelog } from "./wave-changelog.ts";

/** All contracts by name; a retired one stays while a thread may still hold it. */
export const AGENT_CONTRACTS: { readonly [name: string]: AgentContract<unknown> } = {
  [PLANNER_DONE.name]: PLANNER_DONE,
  [ORCHESTRATION_DONE.name]: ORCHESTRATION_DONE,
  [WAVE_CHANGELOG.name]: WAVE_CHANGELOG,
};
