// Builders of a brainstorm for the panel's tests: records and graph nodes start from the published sample, `fields` overwrite them.
import type { BrainstormRecordName, GraphNodeKind, GraphStatus, WorkNode, WorkState } from "agent-factory/answers"
import { SAMPLE_BRAINSTORM as SAMPLE } from "@/lib/domain/__tests__/brainstormSample"
import type { Brainstorm, BrainstormGraphNode, BrainstormItem, BrainstormRef } from "@/lib/domain/brainstorm"

export const REF: BrainstormRef = { repo: "/git/repo", store: "repo/brainstorm" }

export function sampleItem<R extends BrainstormRecordName>(record: R): BrainstormItem<R> {
  const [item] = SAMPLE.logs[record].items
  if (item === undefined) throw new Error(`the sample has no ${record} item`)
  return item
}
// The sample has no points and feedback to start from
const { seq, at, by } = sampleItem("idea")
const META = { seq, at, by }

export const idea = (id: string, fields: Partial<BrainstormItem<"idea">> = {}): BrainstormItem<"idea"> =>
  ({ ...sampleItem("idea"), id, title: id, priority: 0, parked: "no", from: [], ...fields })
export const question = (id: string, from: string[], fields: Partial<BrainstormItem<"question">> = {}): BrainstormItem<"question"> =>
  ({ ...sampleItem("question"), id, title: id, from, ...fields })
export const decision = (id: string, from: string[], fields: Partial<BrainstormItem<"decision">> = {}): BrainstormItem<"decision"> =>
  ({ ...sampleItem("decision"), id, by: "user", title: id, priority: 0, from, ...fields })
/** An approved plan that has not started. */
export const plan = (id: string, fields: Partial<BrainstormItem<"plan">> = {}): BrainstormItem<"plan"> =>
  ({ ...sampleItem("plan"), id, plan_name: id, approved: "yes", architect: "no", factory_plans: [], priority: 0, from: [], ...fields })
export const specification = (id: string, planName: string, fields: Partial<BrainstormItem<"specification">> = {}): BrainstormItem<"specification"> =>
  ({ ...sampleItem("specification"), id, plan_name: planName, title: id, repo: "", priority: 0, from: [], ...fields })
export const point = (id: string, state: BrainstormItem<"point">["state"], from: string[]): BrainstormItem<"point"> =>
  ({ ...META, id, key: id, kind: "minor", state, text: "", file: "", line: 0, waveId: "", wave: "", task: "", why: "", from })
export const feedback = (id: string, from: string[]): BrainstormItem<"feedback"> =>
  ({ ...META, id, kind: "", what: "", cost: "", suggestion: "", task: "", wave: "", from })

export const NODE_TOKENS = { input: 10, output: 5, cacheRead: 100, cacheWrite: 20 }
/** `kind` is any string: a newer factory may send kinds this frontend does not know. */
export const graphNode = (kind: string, id: string, from: string[], fields: Partial<BrainstormGraphNode> = {}): BrainstormGraphNode => ({
  ...SAMPLE.graph.nodes[0], kind: kind as GraphNodeKind, id, title: id, state: null, cost: 1, tokens: NODE_TOKENS, from, status: "open",
  needsOwner: false, ...fields,
})

export const workNode = (kind: WorkNode["kind"], id: string, parent: string | null, state: WorkState, fields: Partial<WorkNode> = {}): WorkNode =>
  ({ id, kind, title: id, parent, state, why: null, progress: null, after: [], actions: [], ...fields })

const WORK_STATE_BY_STATUS: Partial<Record<GraphStatus, WorkState>> = { landed: "done", cancelled: "cancelled", building: "running", parked: "parked" }
const workStateOf = ({ approved }: BrainstormItem<"plan">, status: GraphStatus): WorkState =>
  WORK_STATE_BY_STATUS[status] ?? (approved === "yes" ? "ready" : "draft")

/**
 * The brainstorm of `REF` with these records, a graph node for each of them ("open" unless `statuses` names its id) and `extraNodes`.
 * As from the factory, each plan has a work node, its state by its status; waves and tasks have none.
 */
export function brainstormOf(
  items: { [R in BrainstormRecordName]?: BrainstormItem<R>[] }, extraNodes: BrainstormGraphNode[] = [], statuses: Record<string, GraphStatus> = {},
): Brainstorm {
  const records = Object.keys(SAMPLE.logs) as BrainstormRecordName[]
  const logs = Object.fromEntries(records.map((record) => [record, { seq: 1, items: items[record] ?? [] }])) as Brainstorm["logs"]
  const recordNodes = records.flatMap((record) =>
    (items[record] ?? []).map((item) => graphNode(record, item.id, item.from ?? [], { status: statuses[item.id] ?? "open" })))
  const planWork = (items.plan ?? []).map((item) => workNode("plan", item.id, null, workStateOf(item, statuses[item.id] ?? "open")))
  return { ...SAMPLE, ...REF, work: { nodes: planWork }, logs, graph: { nodes: [...recordNodes, ...extraNodes], roots: [] } }
}
