/**
 * Splits the settled part off a `brainstorm.get` answer, so that a reader who polls gets it once: the waves, tasks, agents
 * and points of plans that ended, most of a grown brainstorm and almost never changed.
 * - `settled.key` is the hash of that part: a caller that names it as `held` already has the part and is answered without it
 * - Any change of the part, a purge or a plan that ends included, changes the key, so a held part is never outdated
 * - The records of ended plans (idea, plan, specification, decision) stay in the answer itself
 * Pure. Consumes `brainstormAnswer`'s answer, provides `splitSettled` for `actions/actions-brainstorm.ts`.
 */
import { createHash } from "node:crypto";
import type { BrainstormAnswer, BrainstormSettledPart, BrainstormSplitAnswer } from "../answers.ts";

function partition<T>(items: readonly T[], isSettled: (item: T) => boolean): { live: T[]; settled: T[] } {
  const live: T[] = [];
  const settled: T[] = [];
  for (const item of items) (isSettled(item) ? settled : live).push(item);
  return { live, settled };
}

/** `held`: the key of the settled part the caller holds, empty for none. */
export function splitSettled(answer: BrainstormAnswer, held: string): BrainstormSplitAnswer {
  const endedPlans = new Set(answer.work.nodes.filter(({ kind, state }) => kind === "plan" && (state === "done" || state === "cancelled")).map(({ id }) => id));
  // The ended plans and, below, what hangs under them: waves, then those waves' tasks.
  const settledIds = new Set(endedPlans);
  for (const kind of ["wave", "task"]) {
    for (const node of answer.work.nodes) if (node.kind === kind && node.parent !== null && settledIds.has(node.parent)) settledIds.add(node.id);
  }
  const points = partition(answer.logs.point.items, (item) => ((item.from ?? []) as string[]).some((id) => endedPlans.has(id)));
  for (const { id } of points.settled) settledIds.add(id);
  const work = partition(answer.work.nodes, ({ id }) => settledIds.has(id) && !endedPlans.has(id));
  const graph = partition(answer.graph.nodes, ({ id, kind, from }) => (kind === "agent" ? from.some((parent) => settledIds.has(parent)) : settledIds.has(id) && !endedPlans.has(id)));
  const part: BrainstormSettledPart = { graphNodes: graph.settled, workNodes: work.settled, points: points.settled };
  const key = createHash("sha256").update(JSON.stringify(part)).digest("base64url");
  return {
    ...answer,
    logs: { ...answer.logs, point: { ...answer.logs.point, items: points.live } },
    graph: { ...answer.graph, nodes: graph.live },
    work: { nodes: work.live },
    settled: { key, part: key === held ? null : part },
  };
}
