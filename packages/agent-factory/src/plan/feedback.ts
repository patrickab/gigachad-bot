/**
 * Feedback about the factory's work, which agents now report as findings.
 * - The old tool `feedback {kind, what, cost?, suggestion?}` stays for agents already running (`actions/agent-tools.ts`,
 *   stored by `report-finding.ts`); `FEEDBACK_SPEC` is its definition
 * - `feedbackFinding` is the one shape a piece of feedback has as a finding: of the old tool's calls and of the old
 *   brainstorm `feedback` records (`scripts/import-feedback.ts`)
 * Provides `storePlanRecord`.
 */
import { obj, oneOf, opt, str, type Static } from "harness-bridge/schema";
import type { Item } from "memory-store";
import type { FindingReport } from "memory-store/exploration";
import { FEEDBACK_KINDS } from "../answers.ts";
import { FactoryError } from "../base/util.ts";
import type { Brainstorm } from "./brainstorm.ts";
import { planRecordOf } from "./plan-store.ts";
import { readPlanState } from "./plan-state.ts";

export const FEEDBACK_TOOL = "feedback";

const FEEDBACK_PARAMS = obj({
  kind: oneOf(FEEDBACK_KINDS, { description: "What the problem concerns" }),
  what: str({ description: "What happened; required, not empty" }),
  cost: opt(str({ description: 'What it cost, e.g. "2 avoidable reviewer and coder rounds"' })),
  suggestion: opt(str({ description: "What would have avoided it" })),
});
export type FeedbackParams = Static<typeof FEEDBACK_PARAMS>;

export const FEEDBACK_SPEC = {
  name: FEEDBACK_TOOL,
  label: "Feedback",
  description:
    "Report one problem with the factory's work, when it happens: what cost runtime or context (read much and needed little, waited, repeated a command, had to guess or re-read).\n- Returns at once; your turn goes on\n- Refused in a session that holds no task",
  promptSnippet: "Report what cost runtime or context, one call per problem, when it happens",
  parameters: FEEDBACK_PARAMS,
};

/** The finding a piece of feedback is stored as. It has no evidence, so only `importFindings` takes it. */
export function feedbackFinding({ what, cost, suggestion }: Pick<FeedbackParams, "what" | "cost" | "suggestion">): FindingReport {
  const [title = ""] = what.trim().split(/[\r\n]/);
  const costText = cost?.trim() ? `Cost: ${cost}` : "";
  const suggestionText = suggestion?.trim() ? `Suggestion: ${suggestion}` : "";
  const problem = [what, costText, suggestionText].filter(Boolean).join("\n\n");
  return { category: "friction", impact: "medium", title: title.trim(), problem, evidence: [] };
}

/** The plan record of the plan store `plan` and its brainstorm; null when the store is no plan. */
export async function storePlanRecord(plan: string): Promise<{ brainstorm: Brainstorm; record: Item } | null> {
  const planState = await readPlanState(plan);
  if (planState === null) return null;
  try {
    return await planRecordOf(planState);
  } catch (error) {
    if (error instanceof FactoryError && error.code === "not_found") return null;
    throw error;
  }
}
