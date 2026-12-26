/**
 * Turns the links between plans, which a plan record's `after` held before links named goals, into links of the plans'
 * goals (contract wave-upstreams, Links of plans). Nothing else reads or writes that field.
 * - Turned before any start (`turnPlanLinks`, `plan-approval.ts`), so that plans queued by plan links keep their order.
 *   Repeating it changes nothing: a goal that has a link already gets it no second time
 * - A line that cannot be turned stays in the record, also past the plan's start, until the plan has a first wave to tell
 *   the supervisor on (`tellDroppedPlanLinks`): an architect may put that wave off to another process
 * - The goals' links and the emptied `after` are two writes, in this order: a cut between them is made up by the next run
 * - The caller of `turnPlanLinks` holds the lock of the plan records
 */
import type { Item } from "memory-store";
import { card } from "../base/card.ts";
import { goalLinkLines, goalLinksOf, linkFaults, linkOf, type GoalLink } from "../wave-graph/goal-links.ts";
import { noteToSupervisor } from "../wave/wave-store.ts";
import { isStartedPlan, type Brainstorm } from "./brainstorm.ts";
import { hasEverLanded } from "./plan-standing.ts";

/** A line of a plan's `after` that became no link of goals, and why. */
type LeftLine = { line: string; why: string };

const planLinkLines = (plan: Item): string[] => (plan.after as string[] | undefined) ?? [];
const goalsOf = (plan: Item, specifications: readonly Item[]): Item[] => specifications.filter((item) => item.plan_name === plan.plan_name);

/** The goals of the plan without a link to another goal of it. */
function firstGoals(plan: Item, specifications: readonly Item[]): Item[] {
  const goals = goalsOf(plan, specifications);
  const goalIds = new Set(goals.map((goal) => goal.id));
  return goals.filter((goal) => !goalLinksOf(goal, specifications).some((link) => goalIds.has(link.id)));
}

/** The goals of the plan that no other goal of it links to. */
function lastGoals(plan: Item, specifications: readonly Item[]): Item[] {
  const goals = goalsOf(plan, specifications);
  const linkedIds = new Set(goals.flatMap((goal) => goalLinksOf(goal, specifications)).map((link) => link.id));
  return goals.filter((goal) => !linkedIds.has(goal.id));
}

/** `specifications` with every first goal of `plan` linked to every last goal of the plan `line` names, or why that cannot be. */
function linkGoals(plan: Item, line: string, plans: readonly Item[], specifications: readonly Item[]): { specifications: readonly Item[] } | { why: string } {
  const { id: upstreamId, reason } = linkOf(line);
  const upstream = plans.find((candidate) => candidate.id === upstreamId);
  if (upstream === undefined) return { why: `${upstreamId} was deleted` };
  const upstreamGoals = lastGoals(upstream, specifications);
  if (upstreamGoals.length === 0) return { why: `${upstreamId} has no specification` };
  const linkingIds = new Set(firstGoals(plan, specifications).map((goal) => goal.id));
  if (linkingIds.size === 0) return { why: `${plan.id} has no specification` };

  const withLinks = (goal: Item): Item => {
    const links = goalLinksOf(goal, specifications);
    const newLinks = upstreamGoals.map(({ id }): GoalLink => ({ id, reason })).filter(({ id }) => !links.some((link) => link.id === id));
    return newLinks.length === 0 ? goal : { ...goal, after: goalLinkLines([...links, ...newLinks]) };
  };
  const linked = specifications.map((item) => (linkingIds.has(item.id) ? withLinks(item) : item));
  const faults = linkFaults(linked, linkingIds);
  return faults.length > 0 ? { why: faults.join("; ") } : { specifications: linked };
}

/** Turns `lines` of `plan` one after another; a line that cannot be turned keeps none of the others from it. */
function linkGoalsByLines(plan: Item, lines: readonly string[], plans: readonly Item[], specifications: readonly Item[]): { specifications: readonly Item[]; left: LeftLine[] } {
  let linked = specifications;
  const left: LeftLine[] = [];
  for (const line of lines) {
    const result = linkGoals(plan, line, plans, linked);
    if ("why" in result) left.push({ line, why: result.why });
    else linked = result.specifications;
  }
  return { specifications: linked, left };
}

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
