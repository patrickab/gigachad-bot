/**
 * The pure rules of links between goals (contract wave-links): goal A needs the result of goal B. A goal is a
 * `specification` record of the brainstorm; its field `after` stores one link per line, `<specification id>` or
 * `<specification id>: <reason>`. A record without the field has the specifications of its own plan that its `from`
 * names as links.
 * Values in, values out: reads no store and no git, and never imports the central branches; callers hand in the live
 * records and how far each upstream is. The links joined with waves are `upstreams.ts`.
 */
import type { Item } from "memory-store";
import { FactoryError } from "../base/util.ts";

/** One goal another needs; `reason` null when none was given. */
export type GoalLink = { id: string; reason: string | null };

/** How far an upstream is, as the caller found it. `held`: the target of the dependent's plan holds its merge. */
export type UpstreamState = "no_wave" | "open" | "built" | "merged" | "held" | "cancelled" | "deleted";
export type LinkStep = "start" | "merge" | "land";

const LINK_LINE = /^([^\s:]+)(?::(.*))?$/s;

function parseLink(line: string): GoalLink | null {
  const match = LINK_LINE.exec(line.trim());
  return match === null ? null : { id: match[1]!, reason: match[2]?.trim() || null };
}

const malformedLineText = (line: string): string => `the link ${JSON.stringify(line)} is malformed: write "<specification id>" or "<specification id>: <reason>"`;

/** The link of one stored line. */
export function linkOf(line: string): GoalLink {
  const link = parseLink(line);
  if (link === null) throw new FactoryError("invalid", malformedLineText(line));
  return link;
}

/** Per list of records, the ids of each plan's specifications: one pass over a list serves every goal read from it. */
const planIdsByList = new WeakMap<readonly Item[], Map<unknown, Set<string>>>();

function planIdsOf(specifications: readonly Item[]): Map<unknown, Set<string>> {
  const known = planIdsByList.get(specifications);
  if (known !== undefined) return known;
  const planIds = new Map<unknown, Set<string>>();
  for (const { id, plan_name } of specifications) planIds.set(plan_name, (planIds.get(plan_name) ?? new Set()).add(id));
  planIdsByList.set(specifications, planIds);
  return planIds;
}

/** The stored lines of a specification; for a record without `after`, the ids its `from` implies. */
function linkLinesOf(specification: Item, specifications: readonly Item[]): string[] {
  const stored = specification.after as string[] | undefined;
  if (stored !== undefined) return stored;
  const planSpecificationIds = planIdsOf(specifications).get(specification.plan_name);
  const origins = new Set((specification.from as string[] | undefined) ?? []);
  return [...origins].filter((id) => planSpecificationIds?.has(id));
}

/** The links of a stored specification, in stored order, older records included. */
export function goalLinksOf(specification: Item, specifications: readonly Item[]): GoalLink[] {
  return linkLinesOf(specification, specifications).map(linkOf);
}

/** The lines to store for these links. */
export function goalLinkLines(links: readonly GoalLink[]): string[] {
  return links.map(({ id, reason }) => (reason === null ? id : `${id}: ${reason}`));
}

/** The links of every one of `specifications`, by its id. */
export const linksByGoal = (specifications: readonly Item[]): Map<string, GoalLink[]> =>
  new Map(specifications.map((item) => [item.id, goalLinksOf(item, specifications)]));

/** The links of the goals `goalIds`, in stored order, one per upstream. */
export function linksOfGoals(goalIds: ReadonlySet<string>, specifications: readonly Item[]): GoalLink[] {
  const links = specifications.filter((specification) => goalIds.has(specification.id)).flatMap((goal) => goalLinksOf(goal, specifications));
  const firstLinks = new Map<string, GoalLink>();
  for (const link of links) if (!firstLinks.has(link.id)) firstLinks.set(link.id, link);
  return [...firstLinks.values()];
}

/** The links of the goals a wave serves to goals beside them: a link among them holds nothing back. */
export function linksBeyondGoals(goalIds: readonly string[], specifications: readonly Item[]): GoalLink[] {
  const servedIds = new Set(goalIds);
  return linksOfGoals(servedIds, specifications).filter((link) => !servedIds.has(link.id));
}

/** The goals beside `goalIds` that link to one of them. */
export function goalsLinkingTo(goalIds: ReadonlySet<string>, specifications: readonly Item[]): Item[] {
  return specifications.filter((goal) => !goalIds.has(goal.id) && goalLinksOf(goal, specifications).some((link) => goalIds.has(link.id)));
}

/** The goals still live that linked to a goal deleted since `goalsBefore`. */
export function goalsLosingUpstream(goalsBefore: readonly Item[], goals: readonly Item[]): Item[] {
  const liveIds = new Set(goals.map((goal) => goal.id));
  return goalsBefore.filter((goal) => liveIds.has(goal.id) && goalLinksOf(goal, goalsBefore).some((link) => !liveIds.has(link.id)));
}

/** Whether a write changed the goal's stored links or its plan; `before` undefined: it added the goal. */
export function hasOtherLinksOrPlan(before: Item | undefined, after: Item): boolean {
  return before === undefined || before.plan_name !== after.plan_name || !Bun.deepEquals(before.after, after.after);
}

/** The specifications of the plan `planName` among all live `specifications`, in topological order of their links: built-on first, ties in the given order. */
export function linkedOrder(planName: string, specifications: readonly Item[]): Item[] {
  const goals = specifications.filter((item) => item.plan_name === planName);
  const goalIds = new Set(goals.map((goal) => goal.id));
  const placed = new Set<string>();
  const isReady = (goal: Item) => !placed.has(goal.id) && goalLinksOf(goal, specifications).every(({ id }) => !goalIds.has(id) || placed.has(id));
  const ordered: Item[] = [];
  while (ordered.length < goals.length) {
    const next = goals.find(isReady);
    // A write of links refuses a cycle; one implied by the `from` of old records leaves no order to land in.
    if (next === undefined) throw new FactoryError("invalid", `the specifications ${goals.filter((goal) => !placed.has(goal.id)).map((goal) => goal.id).join(", ")} build on each other in a cycle`);
    ordered.push(next);
    placed.add(next.id);
  }
  return ordered;
}

/** The nodes reached from `starts` in one or more steps along `nextOf`. */
function reachedFrom(starts: readonly string[], nextOf: ReadonlyMap<string, string[]>): Set<string> {
  const reached = new Set<string>();
  const queue = [...starts];
  for (const node of queue) {
    for (const next of nextOf.get(node) ?? []) {
      if (reached.has(next)) continue;
      reached.add(next);
      queue.push(next);
    }
  }
  return reached;
}

export type LinkChains = { upstreamIds: Set<string>; downstreamIds: Set<string> };

/** The goals `goalIds` wait for and those waiting for them, as `chainsAlong` reaches them. */
export function linkChains(specifications: readonly Item[], goalIds: readonly string[]): LinkChains {
  return chainsAlong(new Map(specifications.map((specification) => [specification.id, goalLinksOf(specification, specifications).map((link) => link.id)])), goalIds);
}

/**
 * What `starts` wait for and what waits for them, each through the whole chain of `upstreamsOf` in its one direction: a
 * dependent of an upstream is in neither.
 */
export function chainsAlong(upstreamsOf: ReadonlyMap<string, string[]>, starts: readonly string[]): LinkChains {
  const dependentsOf = new Map<string, string[]>();
  for (const [dependent, upstreams] of upstreamsOf) {
    for (const upstream of upstreams) dependentsOf.set(upstream, [...(dependentsOf.get(upstream) ?? []), dependent]);
  }
  return { upstreamIds: reachedFrom(starts, upstreamsOf), downstreamIds: reachedFrom(starts, dependentsOf) };
}

/** The nodes from `start` to `end` along `nextOf`, both included; null when `end` is not reachable. */
export function pathBetween(start: string, end: string, nextOf: ReadonlyMap<string, readonly string[]>): string[] | null {
  const visited = new Set<string>();
  const pathFrom = (node: string): string[] | null => {
    if (node === end) return [node];
    if (visited.has(node)) return null;
    visited.add(node);
    for (const next of nextOf.get(node) ?? []) {
      const path = pathFrom(next);
      if (path !== null) return [node, ...path];
    }
    return null;
  };
  return pathFrom(start);
}

/** The first loop along `nextOf` from `node` back to it, named at both ends; null when there is none. */
function loopThrough(node: string, nextOf: ReadonlyMap<string, readonly string[]>): string[] | null {
  for (const next of nextOf.get(node) ?? []) {
    const pathBack = pathBetween(next, node, nextOf);
    if (pathBack !== null) return [node, ...pathBack];
  }
  return null;
}

/** The loop through the first node of `nextOf` that is in one, as `loopThrough` names it; null without a loop. */
export function firstLoop(nextOf: ReadonlyMap<string, readonly string[]>): string[] | null {
  for (const node of nextOf.keys()) {
    const loop = loopThrough(node, nextOf);
    if (loop !== null) return loop;
  }
  return null;
}

/** The loops with distinct members, so that one loop found from two of its links is told once. */
function distinctLoops<Loop extends { members: string[] }>(loops: Loop[]): Loop[] {
  const keys = loops.map((loop) => JSON.stringify([...loop.members].sort()));
  return loops.filter((_, index) => keys.indexOf(keys[index]!) === index);
}

/** The faults of one goal's own lines. */
function lineFaults(goalId: string, lines: readonly string[], liveIds: ReadonlySet<string>): string[] {
  const malformed = lines.filter((line) => parseLink(line) === null).map((line) => `${goalId}: ${malformedLineText(line)}`);
  const linkedIds = lines.flatMap((line) => parseLink(line)?.id ?? []);
  const repeatedIds = new Set(linkedIds.filter((id, index) => linkedIds.indexOf(id) !== index));
  const unknownIds = new Set(linkedIds.filter((id) => !liveIds.has(id)));
  return [
    ...malformed,
    ...[...repeatedIds].map((id) => `${goalId} names the link to ${id} twice`),
    ...(linkedIds.includes(goalId) ? [`${goalId} cannot wait for itself`] : []),
    ...[...unknownIds].map((id) => `${goalId} links to ${id}, which names no live specification`),
  ];
}

/** The loops of goals through a changed goal. */
function goalLoopFaults(linkedIdsOf: ReadonlyMap<string, string[]>, changedIds: ReadonlySet<string>): string[] {
  const loops = [...changedIds].flatMap((goalId) => {
    const loop = loopThrough(goalId, linkedIdsOf);
    return loop === null ? [] : [{ members: loop.slice(1), text: loop.join(" -> ") }];
  });
  return distinctLoops(loops).map((loop) => `goals would wait for each other in a loop: ${loop.text}`);
}

/** The loops of plans closed by a link from or to a changed goal. */
function planLoopFaults(specifications: readonly Item[], linkedIdsOf: ReadonlyMap<string, string[]>, changedIds: ReadonlySet<string>): string[] {
  const planOf = new Map(specifications.map((specification) => [specification.id, String(specification.plan_name)]));
  const linksAcrossPlans = [...linkedIdsOf].flatMap(([from, linkedIds]) =>
    linkedIds.filter((to) => planOf.has(to) && planOf.get(to) !== planOf.get(from)).map((to) => ({ from, to, fromPlan: planOf.get(from)!, toPlan: planOf.get(to)! })),
  );
  const awaitedPlansOf = new Map<string, string[]>();
  for (const { fromPlan, toPlan } of linksAcrossPlans) awaitedPlansOf.set(fromPlan, [...(awaitedPlansOf.get(fromPlan) ?? []), toPlan]);
  const changedLinks = linksAcrossPlans.filter(({ from, to }) => changedIds.has(from) || changedIds.has(to));
  const loops = changedLinks.flatMap((closing) => {
    const plansBack = pathBetween(closing.toPlan, closing.fromPlan, awaitedPlansOf);
    if (plansBack === null) return [];
    const linksBack = plansBack.slice(1).map((toPlan, index) => linksAcrossPlans.find((link) => link.fromPlan === plansBack[index] && link.toPlan === toPlan)!);
    const linkTexts = [closing, ...linksBack].map(({ from, to }) => `${from} -> ${to}`);
    return [{ members: plansBack, text: `${[closing.fromPlan, ...plansBack].join(" -> ")} (links ${linkTexts.join(", ")})` }];
  });
  return distinctLoops(loops).map((loop) => `plans would wait for each other in a loop: ${loop.text}`);
}

/**
 * Every reason why the links of `changedIds` may not stand in this state of all live specification records; empty: they may.
 * Judges only what involves a changed goal, so that an old fault elsewhere refuses nothing.
 */
export function linkFaults(specifications: readonly Item[], changedIds: ReadonlySet<string>): string[] {
  const linesOf = new Map(specifications.map((specification) => [specification.id, linkLinesOf(specification, specifications)]));
  const liveIds = new Set(linesOf.keys());
  // A goal's link to itself is a fault of its lines, not a loop.
  const linkedIdsOf = new Map([...linesOf].map(([id, lines]) => [id, lines.flatMap((line) => parseLink(line)?.id ?? []).filter((linkedId) => linkedId !== id)]));
  return [
    ...[...changedIds].flatMap((goalId) => lineFaults(goalId, linesOf.get(goalId) ?? [], liveIds)),
    ...goalLoopFaults(linkedIdsOf, changedIds),
    ...planLoopFaults(specifications, linkedIdsOf, changedIds),
  ];
}

/** A link and how far its upstream is. `link` of a wave without goals: the upstream wave's id, reason null. */
export type UpstreamLink = { link: GoalLink; state: UpstreamState; isSameRepository: boolean; isSamePlan: boolean };

/** The upstream states that let the dependent take `step`. */
function passingStates(step: LinkStep, { isSameRepository, isSamePlan }: UpstreamLink): UpstreamState[] {
  if (step === "start" && isSameRepository) return ["built", "merged", "held"];
  const isLandingAcrossPlans = step === "land" && isSameRepository && !isSamePlan;
  return isLandingAcrossPlans ? ["held"] : ["merged", "held"];
}

/** The links that still hold back `step`; empty: it may go on. */
export function linksHolding(step: LinkStep, links: readonly UpstreamLink[]): GoalLink[] {
  return links.filter((upstream) => !passingStates(step, upstream).includes(upstream.state)).map((upstream) => upstream.link);
}
