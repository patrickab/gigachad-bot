/**
 * Feedback the agents give about the factory's work: one brainstorm `feedback` record per entry, `from` the plan record
 * of the task's (for the wave reviewer's fit pass the wave's) plan store. Records are only added.
 * - No plan or no such plan store: nothing is stored, the entry stays in the task's session
 * - The tool `feedback {kind, what, cost?, suggestion?}` returns at once and never ends the turn: `FEEDBACK_SPEC` and
 *   `recordFeedback` serve the agent tool table (`actions/agent-tools.ts`) and a task's Pi session (`pi/feedback-tool.ts`)
 * Provides `storePlanRecord`.
 */
import { obj, oneOf, opt, str, type Static } from "harness-bridge/schema";
import { errorText, FactoryError } from "../base/util.ts";
import type { Brainstorm } from "./brainstorm.ts";
import type { Item } from "memory-store";
import { FEEDBACK_KINDS, type FeedbackEntry } from "../answers.ts";
import { planRecordOf } from "./plan-store.ts";
import { readPlanState } from "./plan-state.ts";

export const FEEDBACK_TOOL = "feedback";

/** Whose feedback it is: null when the session holds neither task nor wave; `task` null for a wave's own. */
export interface FeedbackContext {
  task: string | null;
  wave: string | null;
  plan: string | null;
}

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

/** Stores `role`'s feedback for `whose`; `entry` is the stored entry, absent on a refusal. */
export async function recordFeedback(params: FeedbackParams, role: string, whose: () => Promise<FeedbackContext | null>): Promise<{ text: string; isError: boolean; entry?: FeedbackEntry }> {
  const fail = (text: string) => ({ text: `${FEEDBACK_TOOL}: ${text}`, isError: true });
  const { kind, what, cost, suggestion } = params;
  if (what.trim() === "") return fail("what must not be empty");
  const optional = (value: string | undefined) => (value !== undefined && value.trim() !== "" ? value : null);
  try {
    const context = await whose();
    if (context === null || (!context.task && !context.wave)) return fail("this session holds no task");
    const entry: FeedbackEntry = { kind, what, cost: optional(cost), suggestion: optional(suggestion), task: context.task, wave: context.wave, role };
    const stored = await storeFeedback(context.plan, entry);
    return { text: stored ? "Feedback recorded." : "Feedback recorded on the task.", isError: false, entry };
  } catch (error) {
    return fail(errorText(error));
  }
}

const orNull = (value: string) => (value === "" ? null : value);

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

/** Adds the entry to the brainstorm of `plan`'s plan record: true when it landed, false when there is no plan to keep it. */
export async function storeFeedback(plan: string | null, entry: FeedbackEntry): Promise<boolean> {
  const brainstormPlan = plan === null ? null : await storePlanRecord(plan);
  if (brainstormPlan === null) return false;
  const { role, ...fields } = entry;
  const values = { ...fields, cost: fields.cost ?? "", suggestion: fields.suggestion ?? "", task: fields.task ?? "", wave: fields.wave ?? "", from: [brainstormPlan.record.id] };
  await brainstormPlan.brainstorm.logs.feedback.add(values, role);
  return true;
}

/** The entries of the wave `wave` of the plan store `plan`, oldest first; none without a plan. */
export async function waveFeedback(plan: string | null, wave: string): Promise<FeedbackEntry[]> {
  const brainstormPlan = plan === null ? null : await storePlanRecord(plan);
  if (brainstormPlan === null) return [];
  const planRecord = brainstormPlan.record.id;
  const items = await brainstormPlan.brainstorm.logs.feedback.query((item) => item.wave === wave && item.from.includes(planRecord));
  return items.map((item) => ({
    kind: item.kind,
    what: item.what,
    cost: orNull(item.cost),
    suggestion: orNull(item.suggestion),
    task: orNull(item.task),
    wave: orNull(item.wave),
    role: item.by,
  }));
}
