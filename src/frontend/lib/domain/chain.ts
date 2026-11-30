// The shapes of contract chain-interfaces (the repository's chain logs) as `POST /api/factory/call` answers them,
// the sidebar's group model, priority edits of a drag and the live-refresh predicate.

import type { FactoryPlan } from "./factory"

export type ChainRecord = "idea" | "point" | "decision" | "plan" | "specification"
export const CHAIN_RECORDS: readonly ChainRecord[] = ["idea", "point", "decision", "plan", "specification"]
/** The records with a priority field: points have none and are never reordered. */
export type PrioritizedRecord = Exclude<ChainRecord, "point">

/** What every item carries beside its fields; `seq` is the seq of the item's last action. */
export interface ChainItemMeta { id: string; seq: number; at: string; by: string }

/** The editable fields per record. `priority`: higher first, default 0 on add, any finite number. */
export interface ChainFields {
  idea: { title: string; text: string; priority: number }
  point: { title: string; text: string; idea: string[]; state: "open" | "closed" }
  decision: { title: string; text: string; closes_points: string[]; priority: number }
  plan: { plan_name: string; approved: "yes" | "no"; priority: number }
  specification: {
    plan_name: string; title: string; today: string[]; requirements: string[]; constraints: string[]; priority: number
  }
}
export type ChainItem<R extends ChainRecord> = ChainItemMeta & ChainFields[R]
export type ChainIdea = ChainItem<"idea">
export type ChainPoint = ChainItem<"point">
export type ChainDecision = ChainItem<"decision">
export type ChainPlan = ChainItem<"plan">
export type ChainSpecification = ChainItem<"specification">

/** One log: `seq` its last seq, `items` in priority order (highest first; points as the factory serves them). */
export interface ChainLog<R extends ChainRecord> { seq: number; items: ChainItem<R>[] }
export type ChainLogs = { [R in ChainRecord]: ChainLog<R> }

/** `chain.get {repo}`. */
export interface Chain { repo: string; store: string; logs: ChainLogs }
/** `waves.list {origin}`'s `chain`: the repository and store of the session's chain. */
export interface ChainRef { repo: string; store: string }
/** A generated tool of the human role, called through `chain.call {repo, tool, args}`. */
export type ChainTool = `${ChainRecord}_${"add" | "edit" | "purge"}`
/** `chain.flush {repo, plan_name}`: `goals` the count of goals sent. */
export interface ChainFlush { plan: string; goals: number }

/** The Pi custom message type of the diff the supervisor received at a turn. */
export const CHAIN_DIFF_TYPE = "chain-diff"
/** `details` of a `chain-diff` message; its content is the rendered text. */
export interface ChainDiffDetails { repo: string; logs: Partial<Record<ChainRecord, { from_seq: number; to_seq: number }>> }

export type ChainGroupKey = "ideas" | "discuss" | "decisions" | "plans" | "factory"
/** A plan record whose plan store the factory has a version of: `factory` is its `plans.get` answer. */
export interface InFactoryPlan { plan: ChainPlan; factory: FactoryPlan }
/** What the owner last saw: per log its seq, and the plan_names the In factory group listed. */
export interface ChainSeen { logs: Record<ChainRecord, number>; factory: string[] }
export const NOTHING_SEEN: ChainSeen = {
  logs: { idea: 0, point: 0, decision: 0, plan: 0, specification: 0 },
  factory: [],
}
export interface ChainGroup<T> { items: T[]; hasNew: boolean }
export interface ChainGroups {
  ideas: ChainGroup<ChainIdea>
  discuss: ChainGroup<ChainPoint & { ideas: ChainIdea[] }>
  decisions: ChainGroup<ChainDecision & { closedPoints: ChainPoint[] }>
  plans: ChainGroup<ChainPlan & { specifications: ChainSpecification[] }>
  factory: ChainGroup<InFactoryPlan>
}

/** The items of `ids` found in `items`, in ref order; unknown ids are left out. */
function resolveRefs<T extends ChainItemMeta>(ids: readonly string[], items: readonly T[]): T[] {
  const byId = new Map(items.map((item) => [item.id, item]))
  return ids.flatMap((id) => byId.get(id) ?? [])
}

function hasNewerThan(items: readonly ChainItemMeta[], seenSeq: number): boolean {
  return items.some((item) => item.seq > seenSeq)
}

/** The sidebar groups of a chain, each with whether it holds items newer than `seen`. */
export function chainGroups(chain: Chain, inFactory: readonly InFactoryPlan[], seen: ChainSeen): ChainGroups {
  const { idea, point, decision, plan, specification } = chain.logs
  const openPoints = point.items.filter((item) => item.state === "open")
  const factoryNames = new Set(seen.factory)
  return {
    ideas: { items: idea.items, hasNew: hasNewerThan(idea.items, seen.logs.idea) },
    discuss: {
      items: openPoints.map((item) => ({ ...item, ideas: resolveRefs(item.idea, idea.items) })),
      hasNew: hasNewerThan(openPoints, seen.logs.point),
    },
    decisions: {
      items: decision.items.map((item) => ({ ...item, closedPoints: resolveRefs(item.closes_points, point.items) })),
      hasNew: hasNewerThan(decision.items, seen.logs.decision),
    },
    plans: {
      items: plan.items.map((item) => ({
        ...item,
        specifications: specification.items.filter((spec) => spec.plan_name === item.plan_name),
      })),
      hasNew: hasNewerThan(plan.items, seen.logs.plan) || hasNewerThan(specification.items, seen.logs.specification),
    },
    factory: {
      items: [...inFactory],
      hasNew: inFactory.some((entry) => !factoryNames.has(entry.plan.plan_name)),
    },
  }
}

/** `seen` with `group` marked seen at the chain's current seqs (or the current In factory plans). */
export function markGroupSeen(
  seen: ChainSeen, group: ChainGroupKey, chain: Chain, inFactory: readonly InFactoryPlan[],
): ChainSeen {
  const logs = { ...seen.logs }
  switch (group) {
    case "ideas": logs.idea = chain.logs.idea.seq; break
    case "discuss": logs.point = chain.logs.point.seq; break
    case "decisions": logs.decision = chain.logs.decision.seq; break
    case "plans":
      logs.plan = chain.logs.plan.seq
      logs.specification = chain.logs.specification.seq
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

/** Whether a pi-host `sessions_changed` notice may concern the chain store `store`: a path under `/<store>/run/`, or no paths (unknown). */
export function concernsChain(event: { type: string; sessionPaths?: unknown }, store: string): boolean {
  if (event.type !== "sessions_changed") return false
  const paths = event.sessionPaths
  if (!Array.isArray(paths) || paths.length === 0) return true
  const runDirectory = `/${store}/run/`
  return paths.some((path) => typeof path === "string" && path.includes(runDirectory))
}
