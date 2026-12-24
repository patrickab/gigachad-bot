/**
 * The links between plans: how a plan record's `after` names the plans it waits for, and which written `after` is refused
 * (contract plan-links). One line per link: `<plan record id>` or `<plan record id>: <reason>`.
 * Pure, and imports nothing of `brainstorm.ts` or `plan-store.ts`: `brainstorm.ts` checks each written `after` here.
 */
import type { Item } from "memory-store";
import { FactoryError } from "../base/util.ts";

/** One plan another waits for; `reason` null when none was given. */
export type PlanLink = { id: string; reason: string | null };

const LINK_LINE = /^([^\s:]+)(?::(.*))?$/s;

function parsePlanLink(line: string): PlanLink {
  const match = LINK_LINE.exec(line.trim());
  if (match === null) throw new FactoryError("refused", `the link ${JSON.stringify(line)} is malformed: write "<plan record id>" or "<plan record id>: <reason>"`);
  return { id: match[1]!, reason: match[2]?.trim() || null };
}

/** The links of a stored plan record, in stored order; none for a record without `after`. */
export function planLinksOf(item: Item): PlanLink[] {
  return ((item.after as string[] | undefined) ?? []).map(parsePlanLink);
}

/** The path of links from the plan `planId` back to itself, both ends included; null when its links close no loop. */
function linkLoop(planId: string, linkedIdsOf: ReadonlyMap<string, string[]>): string[] | null {
  const visited = new Set<string>();
  const pathBack = (id: string): string[] | null => {
    for (const linkedId of linkedIdsOf.get(id) ?? []) {
      if (linkedId === planId) return [id, planId];
      if (visited.has(linkedId)) continue;
      visited.add(linkedId);
      const path = pathBack(linkedId);
      if (path !== null) return [id, ...path];
    }
    return null;
  };
  return pathBack(planId);
}

/** Refuses the lines `after` written to the plan `planId`, over the brainstorm's live `plans` as they are before the write. */
export function requirePlanLinks(planId: string, after: readonly string[], plans: readonly Item[]): void {
  const refused = (message: string) => new FactoryError("refused", message);
  const linkedIds = after.map((line) => parsePlanLink(line).id);
  if (linkedIds.includes(planId)) throw refused(`${planId} cannot wait for itself`);
  const repeatedId = linkedIds.find((id, index) => linkedIds.indexOf(id) !== index);
  if (repeatedId !== undefined) throw refused(`the links name ${repeatedId} twice`);
  const planNames = new Map(plans.map((plan) => [plan.id, String(plan.plan_name)]));
  const unknownId = linkedIds.find((id) => !planNames.has(id));
  if (unknownId !== undefined) throw refused(`the link to ${unknownId} names no live plan of this brainstorm`);
  const linkedIdsOf = new Map(plans.map((plan) => [plan.id, planLinksOf(plan).map((link) => link.id)]));
  const loop = linkLoop(planId, linkedIdsOf.set(planId, linkedIds));
  if (loop === null) return;
  const namedLoop = loop.map((id) => `${id} (${planNames.get(id)})`).join(" -> ");
  throw refused(`the links would make plans wait for each other in a loop: ${namedLoop}`);
}
