// The factory's brainstorm as `brainstorm.get {repo}` and `waves.list`'s `brainstorm` answer it: the item logs, the graph (mirrors
// agent-factory-dev src/brainstorm-graph.ts), what a card edits, the card tree and open filter, and the live-refresh predicate.

export type BrainstormRecord = "idea" | "question" | "decision" | "plan" | "specification"
export const BRAINSTORM_RECORDS: readonly BrainstormRecord[] = ["idea", "question", "decision", "plan", "specification"]

/** What every item carries beside its fields; `seq` is the seq of the item's last action. */
export interface BrainstormItemMeta { id: string; seq: number; at: string; by: string }

/** The editable fields per record. Refs are item ids. */
export interface BrainstormFields {
  idea: { title: string; text: string; priority: number }
  question: { title: string; text: string; idea: string[]; state: "open" | "answered" }
  decision: { title: string; text: string; closes_questions: string[]; ideas: string[]; priority: number }
  plan: { plan_name: string; approved: "yes" | "no"; priority: number }
  specification: {
    plan_name: string; title: string; ideas: string[]; today: string[]; requirements: string[]; constraints: string[]; priority: number
  }
}
export type BrainstormItem<R extends BrainstormRecord> = BrainstormItemMeta & BrainstormFields[R]
export type BrainstormIdea = BrainstormItem<"idea">
export type BrainstormQuestion = BrainstormItem<"question">
export type BrainstormDecision = BrainstormItem<"decision">
export type BrainstormPlan = BrainstormItem<"plan">
export type BrainstormSpecification = BrainstormItem<"specification">

/** One log: `seq` its last seq, `items` as the factory serves them. */
export interface BrainstormLog<R extends BrainstormRecord> { seq: number; items: BrainstormItem<R>[] }
export type BrainstormLogs = { [R in BrainstormRecord]: BrainstormLog<R> }

export type GraphNodeKind = BrainstormRecord | "wave" | "task"
/** The state of an idea, decision, specification or plan. */
export type WorkState = "brainstorm" | "planned" | "factory" | "landed"

/**
 * One node of the graph.
 *
 * - `state`: question open|answered, a WorkState, a wave's FactoryWaveStage, a task's FactoryTaskState or "pending"
 * - `title`: a plan's plan_name, a wave's `<tag>: <title>`; `cost` in dollars
 * - `from`: parent ids, deduped, may form cycles
 */
export interface GraphNode { kind: GraphNodeKind; id: string; title: string; state: string; cost: number; from: string[] }
/** `roots`: the ids with empty `from`, in node order. */
export interface BrainstormGraph { nodes: GraphNode[]; roots: string[] }

/** The fields of the answer the frontend reads; `tree` stays untyped. */
export interface Brainstorm { repo: string; store: string; logs: BrainstormLogs; graph: BrainstormGraph }
/** The repository and store of a session's brainstorm. */
export type BrainstormRef = Pick<Brainstorm, "repo" | "store">

/** The Pi custom message type of the diff the supervisor received at a turn. */
export const BRAINSTORM_DIFF_TYPE = "brainstorm-diff"
/** `details` of a `brainstorm-diff` message; its content is the rendered text. */
export interface BrainstormDiffDetails { repo: string; logs: Partial<Record<BrainstormRecord, { from_seq: number; to_seq: number }>> }

/** The plan store `plans.get` knows a brainstorm plan by: `<repo dir>/<plan_name>`, repo dir the last segment of `ref.repo`. */
export function planStore(ref: BrainstormRef, planName: string): string {
  const repoDirectory = ref.repo.replace(/\/+$/, "").split("/").pop()
  return `${repoDirectory}/${planName}`
}

const isRecordKind = (kind: GraphNodeKind): kind is BrainstormRecord => (BRAINSTORM_RECORDS as readonly string[]).includes(kind)

/** The log item of a record node; null for a wave or task node and for an item missing from its log. */
export function recordItem(brainstorm: Brainstorm, node: GraphNode): BrainstormItem<BrainstormRecord> | null {
  if (!isRecordKind(node.kind)) return null
  const items: readonly BrainstormItem<BrainstormRecord>[] = brainstorm.logs[node.kind].items
  return items.find((item) => item.id === node.id) ?? null
}

/** A text field of a card; `isLines`: a string[] field edited one line per entry. */
export interface EditableText<R extends BrainstormRecord> { field: keyof BrainstormFields[R]; label: string; isLines: boolean }
export type EditableFields = { [R in BrainstormRecord]: { title: keyof BrainstormFields[R]; texts: EditableText<R>[] } }

const TEXT_FIELD = { field: "text", label: "Text", isLines: false } as const

/** The one table of what a card edits: its title field and its text fields. */
export const EDITABLE_FIELDS: EditableFields = {
  idea: { title: "title", texts: [TEXT_FIELD] },
  question: { title: "title", texts: [TEXT_FIELD] },
  decision: { title: "title", texts: [TEXT_FIELD] },
  plan: { title: "plan_name", texts: [] },
  specification: {
    title: "title",
    texts: [
      { field: "today", label: "Today", isLines: true },
      { field: "requirements", label: "Requirements", isLines: true },
      { field: "constraints", label: "Constraints", isLines: true },
    ],
  },
}

/** One appearance of a node; `key` = the ids of the path from its top-level card joined by "/". */
export interface GraphCard { key: string; node: GraphNode; children: GraphCard[] }

/** The graph as cards: a node with several parents appears under each, a node only on a cycle as a further top-level card. */
export function graphCards(graph: BrainstormGraph): GraphCard[] {
  const nodeById = new Map(graph.nodes.map((node) => [node.id, node]))
  const childrenOf = (id: string) => graph.nodes.filter((node) => node.from.includes(id))
  const reached = new Set<string>()

  const cardOf = (node: GraphNode, path: readonly string[]): GraphCard => {
    reached.add(node.id)
    const cardPath = [...path, node.id]
    const children = childrenOf(node.id)
      .filter((child) => !cardPath.includes(child.id))
      .map((child) => cardOf(child, cardPath))
    return { key: cardPath.join("/"), node, children }
  }

  const rootNodes = graph.roots.flatMap((id) => nodeById.get(id) ?? [])
  const cards = rootNodes.map((node) => cardOf(node, []))
  for (const node of graph.nodes) {
    if (!reached.has(node.id)) cards.push(cardOf(node, []))
  }
  return cards
}

const FINISHED_STATES = new Set(["answered", "landed", "merged", "done", "cancelled"])

export function isNodeFinished(node: GraphNode): boolean {
  return FINISHED_STATES.has(node.state)
}

/** The cards whose node is not finished or that hold such a card, children filtered the same way. */
export function openCards(cards: readonly GraphCard[]): GraphCard[] {
  return cards.flatMap((card) => {
    const children = openCards(card.children)
    const isKept = !isNodeFinished(card.node) || children.length > 0
    return isKept ? [{ ...card, children }] : []
  })
}

/** Whether a pi-host `sessions_changed` notice may concern the brainstorm store `store`: a path under `/<store>/run/`, or no paths (unknown). */
export function concernsBrainstorm(event: { type: string; sessionPaths?: unknown }, store: string): boolean {
  if (event.type !== "sessions_changed") return false
  const paths = event.sessionPaths
  if (!Array.isArray(paths) || paths.length === 0) return true
  const runDirectory = `/${store}/run/`
  return paths.some((path) => typeof path === "string" && path.includes(runDirectory))
}
