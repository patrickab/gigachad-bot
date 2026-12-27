// The factory's brainstorm as `brainstorm.get {repo}` and `waves.list`'s `brainstorm` answer it, and what of it is gigachad-bot's own:
// the per-record fields, what a card edits and the diff notice.
// - The answer, its logs, graph and record names are the factory release's (`agent-factory/answers`, the
//   committed copy in `lib/factory-answers`, contract factory-answer-types); import graph types from there. Type imports only: the bundle
//   carries nothing of the release
// - The package types an item as its meta plus `Record<string, unknown>`; `BrainstormFields` narrows it per record (`narrowBrainstorm`)
// - `Brainstorm` reads `version` as optional: an answer without it counts as 1 (contract answer-version)
// - An item's record fields are optional (`BrainstormItem`): items written before a field existed lack it; readers default it
// - A graph node's cache token kinds are optional (`BrainstormGraphTokens`): an older factory sends only input and output;
//   readers take an absent kind as unknown
// - `work` and a plan's `after` are absent from an older factory's answer
// - `settledPlans` and `unloadedTextIds` name what of a slim answer is not loaded; `BrainstormDetails` is what loads it

import type {
  BrainstormAnswer, BrainstormDetails as FactoryBrainstormDetails, BrainstormGraph, BrainstormItem as FactoryBrainstormItem, BrainstormLog,
  BrainstormPlanPart as FactoryBrainstormPlanPart, BrainstormRecordName, BrainstormSettledPlan, GraphNode, GraphStatus, GraphTokens, WorkGraph,
} from "agent-factory/answers"
import type { FactoryVersioned } from "./factory"

/** Records a plan's stores report back under its plan record: open points of merged waves and the agents' feedback. */
export type PlanNoteRecord = "point" | "feedback"
/** The records a card edits; plan notes are only shown. */
export type EditableRecordKind = Exclude<BrainstormRecordName, PlanNoteRecord>

/**
 * The fields per record, the factory's items narrowed to what the frontend reads. Refs are item ids; `from` (parent ids) links
 * records, only links between specifications order plans. Extends the record names so a record the factory adds fails the type check until it is named here.
 *
 * - decision: answers the questions its `from` names
 * - plan: `factory_plans` non-empty once the plan started; its `after` is a leftover of older factories
 * - specification: `repo` empty = the brainstorm's repo; the factory's `after` lines name the specifications it waits
 *   for, read them as links from `Brainstorm.work`
 */
export interface BrainstormFields extends Record<BrainstormRecordName, object> {
  idea: { title: string; text: string; priority: number; parked: "yes" | "no"; from: string[] }
  question: { title: string; text: string; from: string[] }
  decision: { title: string; text: string; priority: number; from: string[] }
  plan: {
    plan_name: string; approved: "yes" | "no"; architect: "yes" | "no"; factory_plans: string[]; priority: number; from: string[]
    after: string[]; parked: "yes" | "no"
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
/** An item of record `R`: meta always, record fields only when the factory wrote them (an old item lacks newer ones). */
export type BrainstormItem<R extends BrainstormRecordName> = FactoryBrainstormItem & Partial<BrainstormFields[R]> & {
  /** The ids of the sessions the record belongs to; absent on a record older than the field. */
  sessions?: string[]
}
export type BrainstormIdea = BrainstormItem<"idea">
export type BrainstormQuestion = BrainstormItem<"question">
export type BrainstormDecision = BrainstormItem<"decision">
export type BrainstormPlan = BrainstormItem<"plan">
export type BrainstormSpecification = BrainstormItem<"specification">
export type BrainstormPoint = BrainstormItem<"point">
export type BrainstormFeedback = BrainstormItem<"feedback">

/**
 * A graph node's status. "cancelled": a plan whose factory plans had waves, all cancelled, none landed; or a specification
 * whose only plan is so.
 */
export type BrainstormStatus = GraphStatus

/** A graph node's tokens; `cacheRead` and `cacheWrite` absent from an older factory (unknown). */
export type BrainstormGraphTokens = Pick<GraphTokens, "input" | "output"> & Partial<Pick<GraphTokens, "cacheRead" | "cacheWrite">>
export type BrainstormGraphNode = Omit<GraphNode, "tokens"> & { tokens: BrainstormGraphTokens | null }

/** The factory's `brainstorm.get` answer with each log's items narrowed to their record's fields and its graph's tokens widened. */
export type Brainstorm = Omit<FactoryVersioned<BrainstormAnswer>, "logs" | "graph" | "work"> & {
  logs: { [R in BrainstormRecordName]: Omit<BrainstormLog, "items"> & { items: BrainstormItem<R>[] } }
  graph: Omit<BrainstormGraph, "nodes"> & { nodes: BrainstormGraphNode[] }
  /** The plans, waves and tasks with their dependencies; absent from an older factory. */
  work?: WorkGraph
  /** The ended plans whose part is not loaded, by plan id; a loaded plan is not in it. Absent from a whole answer. */
  settledPlans?: Record<string, BrainstormSettledPlan>
  /** Ids of the items whose texts are not loaded yet. Absent from a whole answer. */
  unloadedTextIds?: ReadonlySet<string>
}
/** What hangs under one ended plan, narrowed like `Brainstorm`. */
export type BrainstormPlanPart = Omit<FactoryBrainstormPlanPart, "graphNodes" | "points" | "feedback"> & {
  graphNodes: BrainstormGraphNode[]
  points: BrainstormPoint[]
  feedback: BrainstormFeedback[]
}
/** The factory's `brainstorm.details` answer with its parts narrowed. */
export type BrainstormDetails = Omit<FactoryBrainstormDetails, "plans"> & { plans: Record<string, { key: string; part: BrainstormPlanPart }> }
/** The repository and store of a session's brainstorm. */
export type BrainstormRef = Pick<BrainstormAnswer, "repo" | "store">

/** Reads the answer's items by their record's fields: the factory writes them, the frontend trusts it without checking each item. */
export const narrowBrainstorm = (answer: BrainstormAnswer): Brainstorm => answer as Brainstorm

/** The Pi custom message type of the diff the supervisor received at a turn. */
export const BRAINSTORM_DIFF_TYPE = "brainstorm-diff"
/** The records a diff notice lists, in this order; keyed by every record name so the type check catches one the factory adds. */
const DIFF_RECORD_ORDER: Record<BrainstormRecordName, true> = {
  idea: true, question: true, decision: true, plan: true, specification: true, point: true, feedback: true,
}
export const DIFF_RECORDS = Object.keys(DIFF_RECORD_ORDER) as BrainstormRecordName[]

/** A text field of a card; `isLines`: a string[] field edited one line per entry. */
export interface EditableText<R extends BrainstormRecordName> { field: keyof BrainstormFields[R]; label: string; isLines: boolean }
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
