/**
 * Splits a `brainstorm.get` answer for a reader that shows it closed first: the slim answer and the part of each ended
 * plan, which together hold exactly the whole answer's items and nodes.
 * - A plan's part is its waves, their tasks, the agents of these and of the plan, its points and its feedback; the
 *   records themselves (idea, question, decision, plan, specification) stay in the slim answer
 * - Its specifications stand whole in the part and in the slim answer, there without their long texts only when asked to;
 *   where several ended plans share a name each part holds them, where a plan that has not ended shares it they stay whole
 *   in the slim answer alone
 * - An agent or item that names several ended plans belongs to the first it names
 * - A settled wave or task that a node outside its plan's part waits for stands in the slim `work` and in the part
 * - `key` changes with any change of the part, a purge included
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

type PlanPart = Required<BrainstormPlanPart>;

interface Settlement {
  parts: Map<string, PlanPart>;
  /** The ended plan whose part holds the id; undefined for what stays. */
  partOf: (id: string) => string | undefined;
}

/** Gives each ended plan's part the specifications that name the plan, unless a plan that has not ended has that name too. */
function distributeSpecifications({ logs }: BrainstormAnswer, parts: Settlement["parts"]): void {
  const plansByName = Map.groupBy(logs.plan.items, (plan) => plan.plan_name);
  for (const specification of logs.specification.items) {
    const plans = plansByName.get(specification.plan_name) ?? [];
    const planParts = plans.flatMap(({ id }) => parts.get(id) ?? []);
    const haveAllEnded = planParts.length === plans.length;
    if (haveAllEnded) planParts.forEach((part) => part.specifications.push(specification));
  }
}

function settlementOf(answer: BrainstormAnswer): Settlement {
  const endedPlans = endedPlanIds(answer);
  const planOf = planOfSettledIds(answer, endedPlans);
  const parts = new Map(endedPlans.map((id): [string, PlanPart] => [id, { graphNodes: [], workNodes: [], points: [], feedback: [], specifications: [] }]));
  const partOf = (id: string) => (parts.has(id) ? undefined : planOf.get(id));
  const distribute = <T extends { id: string }>(entries: readonly T[], listOf: (part: PlanPart) => T[]) => {
    for (const entry of entries) {
      const plan = partOf(entry.id);
      if (plan !== undefined) listOf(parts.get(plan)!).push(entry);
    }
  };
  distribute<GraphNode>(answer.graph.nodes, (part) => part.graphNodes);
  distribute<WorkNode>(answer.work.nodes, (part) => part.workNodes);
  distribute<BrainstormItem>(answer.logs.point.items, (part) => part.points);
  distribute<BrainstormItem>(answer.logs.feedback.items, (part) => part.feedback);
  distributeSpecifications(answer, parts);
  return { parts, partOf };
}

/** Hashes a record as its `id` and `seq`: the log gives every edit a new `seq`, and the record texts are long. */
function partKey(part: PlanPart): string {
  const versionsOf = (records: readonly BrainstormItem[]) => records.map(({ id, seq }) => [id, seq]);
  const hashed = { ...part, points: versionsOf(part.points), feedback: versionsOf(part.feedback), specifications: versionsOf(part.specifications) };
  return createHash("sha256").update(JSON.stringify(hashed)).digest("base64url");
}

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

function settledPlan(part: PlanPart): BrainstormSettledPlan {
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

function withoutTexts(specification: BrainstormItem): BrainstormItem {
  const { today, requirements, constraints, ...rest } = specification;
  return rest;
}

/** The answer of `brainstorm.get` with `foldEnded`; `foldSpecificationTexts` leaves out the texts of the parts' specifications. */
export function slimAnswer(answer: BrainstormAnswer, { foldSpecificationTexts = false } = {}): BrainstormSlimAnswer {
  const { parts, partOf } = settlementOf(answer);
  const isLive = ({ id }: { id: string }) => partOf(id) === undefined;
  const awaited = awaitedFromOutside(answer.work.nodes, partOf);
  const foldedSpecifications = new Set(foldSpecificationTexts ? [...parts.values()].flatMap((part) => part.specifications) : []);
  const slimItem = (item: BrainstormItem) => (foldedSpecifications.has(item) ? withoutTexts(item) : item);
  const slimLog = (name: BrainstormRecordName): BrainstormLog => {
    const log = answer.logs[name];
    return { ...log, items: log.items.filter(isLive).map(slimItem) };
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
