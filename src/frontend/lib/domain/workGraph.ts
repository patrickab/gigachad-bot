// The factory's one graph of plans, waves and tasks (contract work-graph): `work` of the `brainstorm.get` answer.
// - Hand-written until a promoted release publishes these types in `agent-factory/answers`; the import then replaces them,
//   so the shape must stay exactly the contract's
// - lib/domain/factoryAnswers.ts checks an answer by kind only: a newer release may send a state or action not named here

export type WorkKind = "plan" | "wave" | "task"
/**
 * - draft: a plan the owner has not approved
 * - waiting: starts by itself once every `after` link is fulfilled
 * - ready: nothing left to wait for, not started yet
 * - done: a landed plan, a merged wave, a merged task
 * - cancelled: final without result
 * - stuck: does not go on by itself
 */
export type WorkState = "draft" | "waiting" | "ready" | "running" | "done" | "cancelled" | "stuck"
/** `fulfilled`: the dependency no longer holds the node back. `reason`: the text of a plan's link; null for waves and tasks. */
export type WorkLink = { id: string; reason: string | null; fulfilled: boolean }
/** What the owner may do to a plan now through `brainstorm.call` (contract plan-links). */
export type WorkAction = "approve" | "withdraw" | "edit_links"
export type WorkNode = {
  kind: WorkKind
  /** The id of the same node in the brainstorm's `graph.nodes`, which holds its cost, time and agents. */
  id: string
  title: string
  state: WorkState
  /** What a `stuck` node needs or a `waiting` node waits for; null when the state says it all. */
  why: string | null
  progress: { done: number; total: number } | null
  /** The node that holds it: null for a plan, a plan for a wave, a wave for a task. */
  parent: string | null
  /** What it waits for, in stored order; always siblings (same kind and parent), never a loop. */
  after: WorkLink[]
  /** Empty for waves and tasks. */
  actions: WorkAction[]
}
export type WorkGraph = { nodes: WorkNode[] }
