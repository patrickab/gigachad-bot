// The factory's brainstorm answers with the fields of each record type, and which of them a card edits.
// Types of the factory release are imported as types only, so the bundle carries none of it.

import type {
  BrainstormAnswer, BrainstormDetails as FactoryBrainstormDetails, BrainstormGraph, BrainstormItem as FactoryBrainstormItem, BrainstormLog,
  BrainstormPlanPart as FactoryBrainstormPlanPart, BrainstormRecordName, BrainstormSettledPlan, GraphNode, GraphStatus, GraphTokens, WorkGraph,
} from "agent-factory/answers"
import type { FactoryVersioned } from "./factory"

/** Records reported back under a plan: open points of merged waves and the agents' feedback. */
export type PlanNoteRecord = "point" | "feedback"
/** The records a card edits; plan notes are only shown. */
export type EditableRecordKind = Exclude<BrainstormRecordName, PlanNoteRecord>

/**
 * The fields per record the frontend reads. `from` holds the ids of parent items; only links between specifications order plans.
 *
 * - decision: answers the questions its `from` names
 * - plan: `factory_plans` is non-empty once the plan started
 * - specification: an empty `repo` is the brainstorm's repo; what it waits for is in `Brainstorm.work`
 */
export interface BrainstormFields extends Record<BrainstormRecordName, object> {
  idea: { title: string; text: string; priority: number; parked: "yes" | "no"; from: string[] }
  question: { title: string; text: string; from: string[] }
  decision: { title: string; text: string; priority: number; from: string[] }
  plan: {
    plan_name: string; approved: "yes" | "no"; architect: "yes" | "no"; factory_plans: string[]; priority: number; from: string[]
    /** Only older factories write it. */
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
/** An item of record `R`. Record fields are optional: an item written before a field existed lacks it. */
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

/** "cancelled": a plan whose waves were all cancelled with none landed, or a specification whose only plan is so. */
export type BrainstormStatus = GraphStatus

/** `cacheRead` and `cacheWrite` are absent, so unknown, from an older factory. */
export type BrainstormGraphTokens = Pick<GraphTokens, "input" | "output"> & Partial<Pick<GraphTokens, "cacheRead" | "cacheWrite">>
export type BrainstormGraphNode = Omit<GraphNode, "tokens"> & { tokens: BrainstormGraphTokens | null }

/** The `brainstorm.get` answer, also part of `waves.list`. */
export type Brainstorm = Omit<FactoryVersioned<BrainstormAnswer>, "logs" | "graph" | "work"> & {
  logs: { [R in BrainstormRecordName]: Omit<BrainstormLog, "items"> & { items: BrainstormItem<R>[] } }
  graph: Omit<BrainstormGraph, "nodes"> & { nodes: BrainstormGraphNode[] }
  /** Absent from an older factory. */
  work?: WorkGraph
  /** The ended plans whose part is not loaded, by plan id; a loaded plan is not in it. Absent from a whole answer. */
  settledPlans?: Record<string, BrainstormSettledPlan>
}
/** What hangs under one ended plan. */
export type BrainstormPlanPart = Omit<FactoryBrainstormPlanPart, "graphNodes" | "points" | "feedback"> & {
  graphNodes: BrainstormGraphNode[]
  points: BrainstormPoint[]
  feedback: BrainstormFeedback[]
}
/** The `brainstorm.details` answer: loads the parts that `settledPlans` names. */
export type BrainstormDetails = Omit<FactoryBrainstormDetails, "plans"> & { plans: Record<string, { key: string; part: BrainstormPlanPart }> }
/** The repository and store of a session's brainstorm. */
export type BrainstormRef = Pick<BrainstormAnswer, "repo" | "store">

/** Reads the answer's items by their record's fields: the factory writes them, the frontend trusts it without checking each item. */
export const narrowBrainstorm = (answer: BrainstormAnswer): Brainstorm => answer as Brainstorm

/** The Pi custom message type of the diff the supervisor received at a turn. */
export const BRAINSTORM_DIFF_TYPE = "brainstorm-diff"
/** The records a diff notice lists, in this order. */
const DIFF_RECORD_ORDER: Record<BrainstormRecordName, true> = {
  idea: true, question: true, decision: true, plan: true, specification: true, point: true, feedback: true,
}
export const DIFF_RECORDS = Object.keys(DIFF_RECORD_ORDER) as BrainstormRecordName[]

/** A text field of a card; `isLines`: a string[] field edited one line per entry. */
export interface EditableText<R extends BrainstormRecordName> { field: keyof BrainstormFields[R]; label: string; isLines: boolean }
export type EditableFields = { [R in EditableRecordKind]: { title: keyof BrainstormFields[R]; texts: EditableText<R>[] } }

const TEXT_FIELD = { field: "text", label: "Text", isLines: false } as const

/** The title field and text fields a card edits, per record. */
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
