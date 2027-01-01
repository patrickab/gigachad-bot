/**
 * Splits a `brainstorm.get` answer for a reader that shows it closed first: the slim answer and the part of each ended
 * plan, which together hold exactly the whole answer's items and nodes.
 * - A plan's part is its waves, their tasks, the agents of these and of the plan, its points and its feedback; the
 *   records themselves (idea, question, decision, plan, specification) stay in the slim answer
 * - An agent or item that names several ended plans belongs to the first it names
 * - A settled wave or task that a node outside its plan's part waits for stands in the slim `work` and in the part
 * - `key` is the hash of the part, so any change of it, a purge included, changes the key
 * Pure. Consumes `brainstormAnswer`'s answer, provides `slimAnswer` and `planDetails` for `actions/actions-brainstorm.ts`.
 */
import { createHash } from "node:crypto";
import {
  BRAINSTORM_RECORDS, type BrainstormAnswer, type BrainstormDetails, type BrainstormItem, type BrainstormLog, type BrainstormLook,
  type BrainstormPlanPart, type BrainstormRecordName, type BrainstormSettledPlan, type BrainstormSlimAnswer, type GraphNode, type GraphSpan, type GraphTokens, type WorkNode,
} from "../answers.ts";

/** The ended plan each settled node, item and ended plan itself belongs to, by id. */
type PlanOfId = ReadonlyMap<string, string>;

function endedPlanIds({ work }: BrainstormAnswer): string[] {
  return work.nodes.filter(({ kind, state }) => kind === "plan" && (state === "done" || state === "cancelled")).map(({ id }) => id);
}

function planOfSettledIds({ logs, graph, work }: BrainstormAnswer, endedPlans: readonly string[]): PlanOfId {
  const planOf = new Map(endedPlans.map((id) => [id, id]));
  const settle = (id: string, parents: readonly string[]) => {
    const parent = parents.find((parentId) => planOf.has(parentId));
    if (parent !== undefined) planOf.set(id, planOf.get(parent)!);
  };
  // Holders first: a task is settled through its wave, an agent through either.
  for (const kind of ["wave", "task"]) {
    for (const node of work.nodes) if (node.kind === kind && node.parent !== null) settle(node.id, [node.parent]);
  }
  for (const node of graph.nodes) if (node.kind === "agent") settle(node.id, node.from);
  for (const item of [...logs.point.items, ...logs.feedback.items]) settle(item.id, (item.from ?? []) as string[]);
  return planOf;
}

interface Settlement {
  parts: Map<string, BrainstormPlanPart>;
  /** The ended plan whose part holds the id; undefined for what stays. */
  partOf: (id: string) => string | undefined;
}

function settlementOf(answer: BrainstormAnswer): Settlement {
  const endedPlans = endedPlanIds(answer);
  const planOf = planOfSettledIds(answer, endedPlans);
  const parts = new Map(endedPlans.map((id): [string, BrainstormPlanPart] => [id, { graphNodes: [], workNodes: [], points: [], feedback: [] }]));
  const partOf = (id: string) => (parts.has(id) ? undefined : planOf.get(id));
  const distribute = <T extends { id: string }>(entries: readonly T[], listOf: (part: BrainstormPlanPart) => T[]) => {
    for (const entry of entries) {
      const plan = partOf(entry.id);
      if (plan !== undefined) listOf(parts.get(plan)!).push(entry);
    }
  };
  distribute<GraphNode>(answer.graph.nodes, (part) => part.graphNodes);
  distribute<WorkNode>(answer.work.nodes, (part) => part.workNodes);
  distribute<BrainstormItem>(answer.logs.point.items, (part) => part.points);
  distribute<BrainstormItem>(answer.logs.feedback.items, (part) => part.feedback);
  return { parts, partOf };
}

const partKey = (part: BrainstormPlanPart): string => createHash("sha256").update(JSON.stringify(part)).digest("base64url");

/** `end` null while any of `nodes` has none. */
function spanOver(nodes: readonly GraphNode[]): GraphSpan | null {
  const spans = nodes.flatMap(({ span }) => span ?? []);
  if (spans.length === 0) return null;
  // ISO times of one format sort as text.
  const start = spans.map((span) => span.start).sort()[0]!;
  const ends = spans.flatMap((span) => span.end ?? []).sort();
  return { start, end: ends.length < spans.length ? null : ends.at(-1)! };
}

/** Null when there are no values or one is unknown. */
function sumOfKnown<T>(values: readonly (T | null)[], add: (sum: T, value: T) => T): T | null {
  const known = values.filter((value): value is T => value !== null);
  return known.length === 0 || known.length < values.length ? null : known.reduce(add);
}

const addTokens = (sum: GraphTokens, tokens: GraphTokens): GraphTokens => ({
  input: sum.input + tokens.input,
  output: sum.output + tokens.output,
  cacheWrite: sum.cacheWrite + tokens.cacheWrite,
  cacheRead: sum.cacheRead + tokens.cacheRead,
});

function settledPlan(part: BrainstormPlanPart): BrainstormSettledPlan {
  const tasks = part.graphNodes.filter(({ kind }) => kind === "task");
  const agents = part.graphNodes.filter(({ kind }) => kind === "agent");
  const uniqueAgents = [...new Map(agents.map((node) => [node.agent?.handle ?? node.id, node])).values()];
  return {
    key: partKey(part),
    span: spanOver(part.graphNodes),
    tasksDone: tasks.filter(({ state }) => state === "done").length,
    tasksTotal: tasks.length,
    openPoints: part.points.filter(({ state }) => state === "open").length,
    tokens: sumOfKnown(uniqueAgents.map(({ tokens }) => tokens), addTokens),
    cost: sumOfKnown(uniqueAgents.map(({ cost }) => cost), (sum, cost) => sum + cost),
  };
}

/** The settled nodes that a node outside their plan's part names in `after` or `waitsFor`, with their holders below the plan. */
function awaitedFromOutside(nodes: readonly WorkNode[], partOf: Settlement["partOf"]): Set<string> {
  const nodeById = new Map(nodes.map((node) => [node.id, node]));
  const awaited = new Set<string>();
  const keepWithHolders = (id: string | null) => {
    if (id === null || partOf(id) === undefined) return;
    awaited.add(id);
    keepWithHolders(nodeById.get(id)?.parent ?? null);
  };
  for (const node of nodes) {
    const awaitedIds = [...node.after.map(({ id }) => id), ...(node.waitsFor ?? [])];
    for (const id of awaitedIds) if (partOf(id) !== partOf(node.id)) keepWithHolders(id);
  }
  return awaited;
}

/** The answer of `brainstorm.get` with `foldEnded`. */
export function slimAnswer(answer: BrainstormAnswer): BrainstormSlimAnswer {
  const { parts, partOf } = settlementOf(answer);
  const isLive = ({ id }: { id: string }) => partOf(id) === undefined;
  const awaited = awaitedFromOutside(answer.work.nodes, partOf);
  const slimLog = (name: BrainstormRecordName): BrainstormLog => {
    const log = answer.logs[name];
    return { ...log, items: log.items.filter(isLive) };
  };
  return {
    ...answer,
    logs: Object.fromEntries(BRAINSTORM_RECORDS.map((name) => [name, slimLog(name)])) as BrainstormLook["logs"],
    graph: { ...answer.graph, nodes: answer.graph.nodes.filter(isLive) },
    work: { nodes: answer.work.nodes.filter((node) => isLive(node) || awaited.has(node.id)) },
    settledPlans: Object.fromEntries([...parts].map(([id, part]) => [id, settledPlan(part)])),
  };
}

/** The parts of the ended plans among `planIds`. */
export function planDetails(answer: BrainstormAnswer, planIds: readonly string[]): BrainstormDetails["plans"] {
  const { parts } = settlementOf(answer);
  const asked = [...parts].filter(([id]) => planIds.includes(id));
  return Object.fromEntries(asked.map(([id, part]) => [id, { key: partKey(part), part }]));
}
