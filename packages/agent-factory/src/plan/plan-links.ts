/**
 * Turns the links between plans, which a plan record's `after` held before links named goals, into links of the plans'
 * goals (contract wave-upstreams, Links of plans). Nothing else writes that field; which goals a line links is decided by
 * `wave-graph/links-of-plans.ts`.
 * - Turned before any start (`turnPlanLinks`, `plan-approval.ts`), so that plans queued by plan links keep their order.
 *   Repeating it changes nothing: a goal that has a link already gets it no second time
 * - A line that cannot be turned stays in the record, also past the plan's start, until the plan has a first wave to tell
 *   the supervisor on (`tellDroppedPlanLinks`): an architect may put that wave off to another process
 * - The goals' links and the emptied `after` are two writes, in this order: a cut between them is made up by the next run
 * - The caller of `turnPlanLinks` holds the lock of the plan records
 */
import type { Item } from "memory-store";
import { card } from "../base/card.ts";
import { linkOf } from "../wave-graph/goal-links.ts";
import { goalsOf, linkGoalsByLines, planLinkLines } from "../wave-graph/links-of-plans.ts";
import { noteToSupervisor } from "../wave/wave-store.ts";
import { isStartedPlan, type Brainstorm } from "./brainstorm.ts";
import { hasEverLanded } from "./plan-standing.ts";

/** The lines of `plan` whose plan has not landed; a link to a landed plan is fulfilled. */
async function openLines(brainstorm: Brainstorm, plan: Item, plans: readonly Item[]): Promise<string[]> {
  const specifications = await brainstorm.logs.specification.state();
  const open: string[] = [];
  for (const line of planLinkLines(plan)) {
    const upstream = plans.find((candidate) => candidate.id === linkOf(line).id);
    const isFulfilled = upstream !== undefined && (await hasEverLanded(brainstorm, upstream, goalsOf(upstream, specifications)));
    if (!isFulfilled) open.push(line);
  }
  return open;
}

/** Turns the plan links of every plan that has not started into links of its goals; what cannot be turned stays. */
export async function turnPlanLinks(brainstorm: Brainstorm): Promise<void> {
  const { plan: planLog, specification: specificationLog } = brainstorm.logs;
  const plans = await planLog.state();
  for (const plan of plans.filter((candidate) => !isStartedPlan(candidate) && planLinkLines(candidate).length > 0)) {
    const lines = await openLines(brainstorm, plan, plans);
    let leftLines: string[] = [];
    await specificationLog.appendWith(({ items }) => {
      const { specifications, left } = linkGoalsByLines(plan, lines, plans, items);
      leftLines = left.map(({ line }) => line);
      const changed = specifications.filter((item, index) => item !== items[index]);
      return changed.map((goal) => ({ op: "edit", id: goal.id, data: { after: goal.after as string[] }, reason: `the links of ${plan.id} became links of its goals` }));
    }, "factory");
    if (leftLines.length === planLinkLines(plan).length) continue;
    await planLog.edit(plan.id, { after: leftLines }, "factory", plan.seq, "its links became links of its goals");
  }
}

/**
 * Tells the supervisor on `waveId`, the first wave of the started plan `planId`, which plan links were dropped, and empties
 * them. A link to a landed plan is fulfilled: it goes without a word.
 */
export async function tellDroppedPlanLinks(brainstorm: Brainstorm, planId: string, waveId: string): Promise<void> {
  const plans = await brainstorm.logs.plan.state();
  const plan = plans.find((candidate) => candidate.id === planId);
  if (plan === undefined || planLinkLines(plan).length === 0) return;
  const lines = await openLines(brainstorm, plan, plans);
  if (lines.length > 0) await noteDroppedLinks(plan, lines, plans, await brainstorm.logs.specification.state(), waveId);
  await brainstorm.logs.plan.edit(plan.id, { after: [] }, "factory", plan.seq, "its plan links are fulfilled or the supervisor was told they are dropped");
}

async function noteDroppedLinks(plan: Item, lines: readonly string[], plans: readonly Item[], specifications: readonly Item[], waveId: string): Promise<void> {
  const { left } = linkGoalsByLines(plan, lines, plans, specifications);
  const whyOf = (line: string) => left.find((candidate) => candidate.line === line)?.why ?? "a plan had no specification when this one started";
  const rows = lines.map((line) => ({ label: line, text: whyOf(line) }));
  const title = `the plan ${plan.plan_name} started without ${rows.length === 1 ? "a link" : "links"} to other plans`;
  const advice = "Links now name specifications: add them to a specification's after where the order still matters.";
  const text = `${title}. ${rows.map((row) => `${row.label}: ${row.text}`).join(". ")}. ${advice}`;
  await noteToSupervisor(waveId, text, null, "plan_failed", card("plan", "attention", title, { rows, text: advice }));
}
