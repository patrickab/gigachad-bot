/**
 * The contracts agents hand over their results with and the shapes others share with them, each defined once: TypeScript
 * type, JSON Schema, tool and Python model come from it. Consumes `harness-bridge/schema` alone.
 */
import type { Schema } from "harness-bridge/schema";
import { ARCHITECT_DONE } from "./architect-done.ts";
import { CODE_FINDINGS } from "./code-findings.ts";
import type { AgentContract } from "./contract.ts";
import { FINDING_OUTCOMES } from "./finding-outcomes.ts";
import { findingTranslation, translatedFinding } from "./finding-translation.ts";
import { ORCHESTRATION_DONE } from "./orchestration-done.ts";
import { PAGE_VERDICTS } from "./page-verdicts.ts";
import { PLANNER_DONE } from "./planner-done.ts";
import { finding, severity } from "./shapes.ts";
import { SUBMIT_REPORT } from "./submit-report.ts";
import { SUBMIT_VERDICT } from "./submit-verdict.ts";
import { WAVE_CHANGELOG } from "./wave-changelog.ts";
import { WORKFLOW_LIST } from "./workflow-list.ts";

export { ARCHITECT_DONE, type ArchitectDone } from "./architect-done.ts";
export { CODE_FINDINGS, type CodeFindings } from "./code-findings.ts";
export { checkWritten, readStored, type AgentContract } from "./contract.ts";
export { CLOSING_OUTCOMES, FINDING_OUTCOMES, LEVELS, MAX_SOLUTIONS, OUTCOMES, type FindingOutcomes } from "./finding-outcomes.ts";
export { FINDING_TRANSLATION, type FindingTranslation } from "./finding-translation.ts";
export { ORCHESTRATION_DONE, type OrchestrationDone } from "./orchestration-done.ts";
export { ERROR_KINDS, PAGE_VERDICT_CHOICES, PAGE_VERDICTS, type PageVerdicts } from "./page-verdicts.ts";
export { PLANNER_DONE, type PlannerDone } from "./planner-done.ts";
export {
  AUDIENCES,
  EXPLORATION_CATEGORIES,
  finding,
  IMPACTS,
  isRejecting,
  readSeverity,
  SEVERITIES,
  severity,
  type Finding,
  type Severity,
} from "./shapes.ts";
export { SUBMIT_REPORT, type SubmitReport } from "./submit-report.ts";
export { SUBMIT_VERDICT, type SubmitVerdict } from "./submit-verdict.ts";
export { WAVE_CHANGELOG, type WaveChangelog } from "./wave-changelog.ts";
export { MAX_WORKFLOWS, WORKFLOW_LIST, type WorkflowList } from "./workflow-list.ts";

/**
 * All contracts by name; a retired one stays while a thread may still hold it. The factory makes a tool of each, so
 * `FINDING_TRANSLATION`, which only genai-host's cheap model answers, is not among them.
 */
export const AGENT_CONTRACTS: { readonly [name: string]: AgentContract<unknown> } = {
  [ARCHITECT_DONE.name]: ARCHITECT_DONE,
  [CODE_FINDINGS.name]: CODE_FINDINGS,
  [FINDING_OUTCOMES.name]: FINDING_OUTCOMES,
  [PAGE_VERDICTS.name]: PAGE_VERDICTS,
  [PLANNER_DONE.name]: PLANNER_DONE,
  [ORCHESTRATION_DONE.name]: ORCHESTRATION_DONE,
  [SUBMIT_REPORT.name]: SUBMIT_REPORT,
  [SUBMIT_VERDICT.name]: SUBMIT_VERDICT,
  [WAVE_CHANGELOG.name]: WAVE_CHANGELOG,
  [WORKFLOW_LIST.name]: WORKFLOW_LIST,
};

/** What Python code reads, by class name. */
export const PYTHON_MODELS: { readonly [className: string]: Schema } = {
  Severity: severity,
  Finding: finding,
  TranslatedFinding: translatedFinding,
  FindingTranslation: findingTranslation,
};
