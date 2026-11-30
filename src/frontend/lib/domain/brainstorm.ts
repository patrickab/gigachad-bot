// The shapes of the factory's brainstorm (run/views.md of the store agent-factory-dev/ideas) as `POST /api/factory/call`
// answers them, the sidebar's group model, priority edits of a drag and the live-refresh predicate.

import type { FactoryPlan } from "./factory"

export type BrainstormRecord = "idea" | "question" | "decision" | "plan" | "specification"
export const BRAINSTORM_RECORDS: readonly BrainstormRecord[] = ["idea", "question", "decision", "plan", "specification"]
/** The records with a priority field: questions have none and are never reordered. */
export type PrioritizedRecord = Exclude<BrainstormRecord, "question">

/** What every item carries beside its fields; `seq` is the seq of the item's last action. */
export interface BrainstormItemMeta { id: string; seq: number; at: string; by: string }

/** The editable fields per record. `priority`: higher first, default 0 on add, any finite number. Refs are item ids. */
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

/** One log: `seq` its last seq, `items` in priority order (highest first; questions as the factory serves them). */
export interface BrainstormLog<R extends BrainstormRecord> { seq: number; items: BrainstormItem<R>[] }
export type BrainstormLogs = { [R in BrainstormRecord]: BrainstormLog<R> }

/** The brainstorm's links as ids (look items up in `logs`). */
export interface BrainstormIdeaNode { idea: string; questions: string[]; decisions: string[] }
export interface BrainstormSpecificationNode { specification: string; ideas: BrainstormIdeaNode[] }
export interface BrainstormPlanNode { plan_name: string; plan: string | null; specifications: BrainstormSpecificationNode[] }
export interface BrainstormTree { plans: BrainstormPlanNode[]; ideas: BrainstormIdeaNode[]; questions: string[]; decisions: string[] }

/** `brainstorm.get {repo}`, and `waves.list {origin}`'s `brainstorm`. */
export interface Brainstorm { repo: string; store: string; logs: BrainstormLogs; tree: BrainstormTree }
/** The repository and store of a session's brainstorm. */
export type BrainstormRef = Pick<Brainstorm, "repo" | "store">
/** `brainstorm.flush {repo, plan_name}`: `goals` the ids of the goals written, `changed` whether the plan file changed. */
export interface BrainstormFlush { store: string; plan_name: string; at: string; goals: string[]; changed: boolean }

/** The Pi custom message type of the diff the supervisor received at a turn. */
export const BRAINSTORM_DIFF_TYPE = "brainstorm-diff"
/** `details` of a `brainstorm-diff` message; its content is the rendered text. */
export interface BrainstormDiffDetails { repo: string; logs: Partial<Record<BrainstormRecord, { from_seq: number; to_seq: number }>> }

/** The plan store `plans.get` knows a brainstorm plan by: `<repo dir>/<plan_name>`, repo dir the last segment of `ref.repo`. */
export function planStore(ref: BrainstormRef, planName: string): string {
  const repoDirectory = ref.repo.replace(/\/+$/, "").split("/").pop()
  return `${repoDirectory}/${planName}`
}

export type BrainstormGroupKey = "ideas" | "discuss" | "decisions" | "plans" | "factory"
/** A plan record whose plan store the factory has a version of: `factory` is its `plans.get` answer. */
export interface InFactoryPlan { plan: BrainstormPlan; factory: FactoryPlan }
/** What the owner last saw: per log its seq, and the plan_names the In factory group listed. */
export interface BrainstormSeen { logs: Record<BrainstormRecord, number>; factory: string[] }
export const NOTHING_SEEN: BrainstormSeen = {
  logs: { idea: 0, question: 0, decision: 0, plan: 0, specification: 0 },
  factory: [],
}
/** `count` the number the group's summary shows. */
export interface BrainstormGroup<T> { items: T[]; count: number; hasNew: boolean }
export type ListedQuestion = BrainstormQuestion & { ideaItems: BrainstormIdea[] }
export type ListedDecision = BrainstormDecision & { questionItems: BrainstormQuestion[]; ideaItems: BrainstormIdea[] }
export type ListedSpecification = BrainstormSpecification & { ideaItems: BrainstormIdea[] }
export type ListedPlan = BrainstormPlan & { specifications: ListedSpecification[] }
export interface BrainstormGroups {
  ideas: BrainstormGroup<BrainstormIdea>
  discuss: BrainstormGroup<ListedQuestion>
  decisions: BrainstormGroup<ListedDecision>
  plans: BrainstormGroup<ListedPlan>
  factory: BrainstormGroup<InFactoryPlan>
}

/** The items of `ids` found in `items`, in ref order; unknown ids are left out. */
function resolveRefs<T extends BrainstormItemMeta>(ids: readonly string[], items: readonly T[]): T[] {
  const byId = new Map(items.map((item) => [item.id, item]))
  return ids.flatMap((id) => byId.get(id) ?? [])
}

function hasNewerThan(items: readonly BrainstormItemMeta[], seenSeq: number): boolean {
  return items.some((item) => item.seq > seenSeq)
}

function listed<T>(items: T[], hasNew: boolean): BrainstormGroup<T> {
  return { items, count: items.length, hasNew }
}

/** The sidebar groups of a brainstorm, each with whether it holds items newer than `seen`. */
export function brainstormGroups(
  brainstorm: Brainstorm, inFactory: readonly InFactoryPlan[], seen: BrainstormSeen,
): BrainstormGroups {
  const { idea, question, decision, plan, specification } = brainstorm.logs
  const openQuestions = question.items.filter((item) => item.state === "open")
  const answeredQuestions = question.items.filter((item) => item.state !== "open")
  const factoryNames = new Set(seen.factory)
  const withIdeaItems = <T extends { ideas: string[] }>(item: T) => ({ ...item, ideaItems: resolveRefs(item.ideas, idea.items) })
  return {
    ideas: listed(idea.items, hasNewerThan(idea.items, seen.logs.idea)),
    discuss: {
      items: [...openQuestions, ...answeredQuestions].map((item) => ({ ...item, ideaItems: resolveRefs(item.idea, idea.items) })),
      count: openQuestions.length,
      hasNew: hasNewerThan(question.items, seen.logs.question),
    },
    decisions: listed(
      decision.items.map((item) => ({ ...withIdeaItems(item), questionItems: resolveRefs(item.closes_questions, question.items) })),
      hasNewerThan(decision.items, seen.logs.decision),
    ),
    plans: listed(
      plan.items.map((item) => ({
        ...item,
        specifications: specification.items.filter((spec) => spec.plan_name === item.plan_name).map(withIdeaItems),
      })),
      hasNewerThan(plan.items, seen.logs.plan) || hasNewerThan(specification.items, seen.logs.specification),
    ),
    factory: listed([...inFactory], inFactory.some((entry) => !factoryNames.has(entry.plan.plan_name))),
  }
}

/** `seen` with `group` marked seen at the brainstorm's current seqs (or the current In factory plans). */
export function markGroupSeen(
  seen: BrainstormSeen, group: BrainstormGroupKey, brainstorm: Brainstorm, inFactory: readonly InFactoryPlan[],
): BrainstormSeen {
  const logs = { ...seen.logs }
  switch (group) {
    case "ideas": logs.idea = brainstorm.logs.idea.seq; break
    case "discuss": logs.question = brainstorm.logs.question.seq; break
    case "decisions": logs.decision = brainstorm.logs.decision.seq; break
    case "plans":
      logs.plan = brainstorm.logs.plan.seq
      logs.specification = brainstorm.logs.specification.seq
      break
    case "factory": return { logs, factory: inFactory.map((entry) => entry.plan.plan_name) }
  }
  return { logs, factory: [...seen.factory] }
}

export interface PriorityEdit { id: string; priority: number }

/** The edits that move `items[fromIndex]` to index `toIndex` of the reordered list; `items` as served, highest priority first. */
export function priorityEdits(
  items: readonly { id: string; priority: number }[], fromIndex: number, toIndex: number,
): PriorityEdit[] {
  const isIndexInList = (index: number) => Number.isInteger(index) && index >= 0 && index < items.length
  if (!isIndexInList(fromIndex) || !isIndexInList(toIndex)) {
    throw new RangeError(`Indices ${fromIndex} -> ${toIndex} outside a list of ${items.length}`)
  }
  if (fromIndex === toIndex) return []
  const moved = items[fromIndex]
  const rest = items.filter((_, index) => index !== fromIndex)
  const above = rest[toIndex - 1]
  const below = rest[toIndex]
  if (!above) return [{ id: moved.id, priority: below.priority + 1 }]
  if (!below) return [{ id: moved.id, priority: above.priority - 1 }]
  if (above.priority > below.priority) return [{ id: moved.id, priority: (above.priority + below.priority) / 2 }]
  const reordered = [...rest.slice(0, toIndex), moved, ...rest.slice(toIndex)]
  return reordered
    .map((item, index) => ({ item, priority: reordered.length - 1 - index }))
    .filter(({ item, priority }) => item.priority !== priority)
    .map(({ item, priority }) => ({ id: item.id, priority }))
}

/** Whether a pi-host `sessions_changed` notice may concern the brainstorm store `store`: a path under `/<store>/run/`, or no paths (unknown). */
export function concernsBrainstorm(event: { type: string; sessionPaths?: unknown }, store: string): boolean {
  if (event.type !== "sessions_changed") return false
  const paths = event.sessionPaths
  if (!Array.isArray(paths) || paths.length === 0) return true
  const runDirectory = `/${store}/run/`
  return paths.some((path) => typeof path === "string" && path.includes(runDirectory))
}
