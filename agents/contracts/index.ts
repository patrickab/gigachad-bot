/**
 * The contracts agents hand over their results with, each defined once: TypeScript type, JSON Schema and tool come from it.
 * Consumes `harness-bridge/schema` alone, so that every part of the repository can depend on it.
 */
import { ARCHITECT_DONE } from "./architect-done.ts";
import { CODER_DONE } from "./coder-done.ts";
import { COMMIT_MESSAGE } from "./commit-message.ts";
import type { AgentContract } from "./contract.ts";
import { ORCHESTRATION_DONE } from "./orchestration-done.ts";
import { PLANNER_DONE } from "./planner-done.ts";
import { SUBMIT_REPORT } from "./submit-report.ts";
import { SUBMIT_VERDICT } from "./submit-verdict.ts";
import { WAVE_CHANGELOG } from "./wave-changelog.ts";

export { ARCHITECT_DONE, type ArchitectDone } from "./architect-done.ts";
export { CODER_DONE, type CoderDone } from "./coder-done.ts";
export { CHANGELOG_FORMAT, COMMIT_BODY_MAX_CHARS, COMMIT_BODY_MAX_LINES, COMMIT_MESSAGE, COMMIT_TITLE_MAX_CHARS, type CommitMessage } from "./commit-message.ts";
export { checkWritten, readStored, type AgentContract } from "./contract.ts";
export { ORCHESTRATION_DONE, type OrchestrationDone } from "./orchestration-done.ts";
export { PLANNER_DONE, type PlannerDone } from "./planner-done.ts";
export { findingAnswer, type FindingAnswer } from "./shapes.ts";
export { SUBMIT_REPORT, type SubmitReport } from "./submit-report.ts";
export { SUBMIT_VERDICT, type SubmitVerdict } from "./submit-verdict.ts";
export { WAVE_CHANGELOG, type WaveChangelog } from "./wave-changelog.ts";

/** All contracts by name; a retired one stays while a thread may still hold it. */
export const AGENT_CONTRACTS: { readonly [name: string]: AgentContract<unknown> } = {
  [ARCHITECT_DONE.name]: ARCHITECT_DONE,
  [PLANNER_DONE.name]: PLANNER_DONE,
  [CODER_DONE.name]: CODER_DONE,
  [COMMIT_MESSAGE.name]: COMMIT_MESSAGE,
  [ORCHESTRATION_DONE.name]: ORCHESTRATION_DONE,
  [SUBMIT_REPORT.name]: SUBMIT_REPORT,
  [SUBMIT_VERDICT.name]: SUBMIT_VERDICT,
  [WAVE_CHANGELOG.name]: WAVE_CHANGELOG,
};
