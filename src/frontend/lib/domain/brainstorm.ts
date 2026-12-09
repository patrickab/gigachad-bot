// The factory's brainstorm as `brainstorm.get {repo}` and `waves.list`'s `brainstorm` answer it: the item logs, the graph (mirrors
// the deployed core's ~/git/agent-factory/src/brainstorm-graph.ts), what a card edits, and the live-refresh predicate.

/** Records a plan's stores report back under its plan record: open points of merged waves and the agents' feedback. */
export const PLAN_NOTE_RECORDS = ["point", "feedback"] as const
export type PlanNoteRecord = (typeof PLAN_NOTE_RECORDS)[number]
/** Every record the factory's brainstorm holds, the one list the frontend knows them by. */
export const BRAINSTORM_RECORDS = ["idea", "question", "decision", "plan", "specification", ...PLAN_NOTE_RECORDS] as const
export type BrainstormRecord = (typeof BRAINSTORM_RECORDS)[number]
/** The records a card edits; plan notes are only shown. */
export type EditableRecordKind = Exclude<BrainstormRecord, PlanNoteRecord>

/** What every item carries beside its fields; `seq` is the seq of the item's last action. */
export interface BrainstormItemMeta { id: string; seq: number; at: string; by: string }

/**
 * The fields per record. Refs are item ids; `from` (parent ids) is the only link between records.
 *
 * - decision: answers the questions its `from` names
 * - plan: `factory_plans` non-empty once its approval started the plan
 * - specification: `repo` empty = the brainstorm's repo
 */
export interface BrainstormFields {
  idea: { title: string; text: string; priority: number; parked: "yes" | "no"; from: string[] }
  question: { title: string; text: string; from: string[] }
  decision: { title: string; text: string; priority: number; from: string[] }
  plan: {
    plan_name: string; approved: "yes" | "no"; architect: "yes" | "no"; factory_plans: string[]; priority: number; from: string[]
  }
  specification: {
    plan_name: string; title: string; repo: string; today: string[]; requirements: string[]; constraints: string[]
    priority: number; from: string[]
  }
  point: {
    key: string; kind: "minor" | "handover" | "risk" | "contract_change"; state: "open" | "closed" | "dropped"; text: string
    file: string; line: number; waveId: string; wave: string; task: string; why: string; from: string[]
  }
  feedback: { kind: string; what: string; cost: string; suggestion: string; task: string; wave: string; from: string[] }
}
export type BrainstormItem<R extends BrainstormRecord> = BrainstormItemMeta & BrainstormFields[R]
export type BrainstormIdea = BrainstormItem<"idea">
export type BrainstormQuestion = BrainstormItem<"question">
export type BrainstormDecision = BrainstormItem<"decision">
export type BrainstormPlan = BrainstormItem<"plan">
export type BrainstormSpecification = BrainstormItem<"specification">
export type BrainstormPoint = BrainstormItem<"point">

/** One log: `seq` its last seq, `items` as the factory serves them. */
export interface BrainstormLog<R extends BrainstormRecord> { seq: number; items: BrainstormItem<R>[] }
export type BrainstormLogs = { [R in BrainstormRecord]: BrainstormLog<R> }

export type GraphNodeKind = BrainstormRecord | "wave" | "task" | "agent"

/** A node's subtree goes open › decided › planned › building › landed; `parked` stands outside, `answered` is a question's only status beside `open`. */
export type GraphStatus = "open" | "decided" | "planned" | "building" | "landed" | "answered" | "parked"

/** An agent node's launch (nulls while none is recorded), its first-request cache share 0..1 and its `contexts.get` handle. */
export interface GraphAgent {
  /** The core's agent type: architect, orchestrator, reviewer, coder, documenter, scout, ... */
  role: string
  tier: string | null
  model: string | null
  thinking: string | null
  cacheShare: number | null
  handle: string
}

/**
 * One node of the graph.
 *
 * - `state`: null for a brainstorm record, a wave's FactoryWaveStage, a task's FactoryTaskState or "pending", an agent's own words
 * - `title`: a plan's plan_name, a wave's `<tag>: <title>`, an agent's description
 * - `cost` in dollars and `tokens`: an agent's own; a plan's, wave's and task's the sum of its agents
 * - `from`: parent ids, deduped, may form cycles; `missing`: ids of `from` the graph does not hold
 * - `status`: derived for its subtree, a question's open|answered, an agent's its parent's; `needsOwner`: an open question or an unapproved plan
 * - `needsOwnerCount` (roots only): nodes needing the owner in the root's subtree, the root included
 */
export interface GraphNode {
  kind: GraphNodeKind
  id: string
  title: string
  state: string | null
  cost: number
  tokens: { input: number; output: number }
  from: string[]
  missing: string[]
  status: GraphStatus
  needsOwner: boolean
  needsOwnerCount?: number
  agent?: GraphAgent
}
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

/** A text field of a card; `isLines`: a string[] field edited one line per entry. */
export interface EditableText<R extends BrainstormRecord> { field: keyof BrainstormFields[R]; label: string; isLines: boolean }
export type EditableFields = { [R in EditableRecordKind]: { title: keyof BrainstormFields[R]; texts: EditableText<R>[] } }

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

/** Whether a pi-host `sessions_changed` notice may concern the brainstorm store `store`: a path under `/<store>/run/`, or no paths (unknown). */
export function concernsBrainstorm(event: { type: string; sessionPaths?: unknown }, store: string): boolean {
  if (event.type !== "sessions_changed") return false
  const paths = event.sessionPaths
  if (!Array.isArray(paths) || paths.length === 0) return true
  const runDirectory = `/${store}/run/`
  return paths.some((path) => typeof path === "string" && path.includes(runDirectory))
}
