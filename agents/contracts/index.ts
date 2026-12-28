/**
 * The contracts agents hand over their results with, each defined once: TypeScript type, JSON Schema and tool come from it.
 * Consumes `harness-bridge/schema` alone, so that every part of the repository can depend on it.
 */
import { ARCHITECT_DONE } from "./architect-done.ts";
import type { AgentContract } from "./contract.ts";
import { ORCHESTRATION_DONE } from "./orchestration-done.ts";
import { PLANNER_DONE } from "./planner-done.ts";
import { SUBMIT_REPORT } from "./submit-report.ts";
import { SUBMIT_VERDICT } from "./submit-verdict.ts";
import { WAVE_CHANGELOG } from "./wave-changelog.ts";

export { ARCHITECT_DONE, type ArchitectDone } from "./architect-done.ts";
export { checkWritten, readStored, type AgentContract } from "./contract.ts";
export { ORCHESTRATION_DONE, type OrchestrationDone } from "./orchestration-done.ts";
export { PLANNER_DONE, type PlannerDone } from "./planner-done.ts";
export { AUDIENCES } from "./shapes.ts";
export { SUBMIT_REPORT, type SubmitReport } from "./submit-report.ts";
export { SUBMIT_VERDICT, type SubmitVerdict } from "./submit-verdict.ts";
export { WAVE_CHANGELOG, type WaveChangelog } from "./wave-changelog.ts";

/** All contracts by name; a retired one stays while a thread may still hold it. */
export const AGENT_CONTRACTS: { readonly [name: string]: AgentContract<unknown> } = {
  [ARCHITECT_DONE.name]: ARCHITECT_DONE,
  [PLANNER_DONE.name]: PLANNER_DONE,
  [ORCHESTRATION_DONE.name]: ORCHESTRATION_DONE,
  [SUBMIT_REPORT.name]: SUBMIT_REPORT,
  [SUBMIT_VERDICT.name]: SUBMIT_VERDICT,
  [WAVE_CHANGELOG.name]: WAVE_CHANGELOG,
};
