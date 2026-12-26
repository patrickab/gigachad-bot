/**
 * The pure rules that turn links between plans, which a plan record's `after` held before links named goals, into links
 * of the plans' goals (contract wave-upstreams, Links of plans): every first goal of the plan waits for every last goal
 * of the plan it names. A goal that has a link already gets it no second time, so turning a line again changes nothing.
 * When lines are turned, what is written and who is told of a line that is left is `plan/plan-links.ts`.
 */
import type { Item } from "memory-store";
import { goalLinkLines, goalLinksOf, linkFaults, linkOf, type GoalLink } from "./goal-links.ts";

/** A line of a plan's `after` that became no link of goals, and why. */
type LeftLine = { line: string; why: string };

export const planLinkLines = (plan: Item): string[] => (plan.after as string[] | undefined) ?? [];
export const goalsOf = (plan: Item, specifications: readonly Item[]): Item[] => specifications.filter((item) => item.plan_name === plan.plan_name);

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
export function linkGoalsByLines(plan: Item, lines: readonly string[], plans: readonly Item[], specifications: readonly Item[]): { specifications: readonly Item[]; left: LeftLine[] } {
  let linked = specifications;
  const left: LeftLine[] = [];
  for (const line of lines) {
    const result = linkGoals(plan, line, plans, linked);
    if ("why" in result) left.push({ line, why: result.why });
    else linked = result.specifications;
  }
  return { specifications: linked, left };
}
