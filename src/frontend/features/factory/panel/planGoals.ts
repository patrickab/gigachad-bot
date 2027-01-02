// The goals of a plan as the tree, the plan's page and a goal's own page show them: each specification with the wave that builds it,
// and each wave that builds none of them.
import type { WorkGraph, WorkNode } from "agent-factory/answers"
import type { CardReference, PlanCard, SpecificationLine } from "./brainstormOverview"
import { nodeLook, shortTitle, type NodeFacts, type StateLook, type StateTone } from "./planGraph/planGraphModel"

export interface Goal {
  /** The specification's id, for a wave without one the wave's. */
  id: string
  /** Every id it is known by: its own and those of its waves. */
  ids: readonly string[]
  title: string
  specification: SpecificationLine | null
  /** The current wave, see `currentWaveOf`; null while none is known. */
  wave: WorkNode | null
  look: StateLook
}

/** What the tree and every link show of a card: the state of its work, its own look without any. */
export function workLook(
  { id, look }: Pick<CardReference, "id" | "look">, nodeById: ReadonlyMap<string, WorkNode>, factsById: ReadonlyMap<string, NodeFacts>,
): StateLook {
  const node = nodeById.get(id)
  return node ? nodeLook(node, factsById) : look
}

/** What moves first, what is over last. */
const TONE_ORDER: readonly StateTone[] = ["running", "review", "merging", "blocked", "owner", "waiting", "done", "quiet"]

const waveIdsOf = ({ waves }: SpecificationLine) => waves.map(({ id }) => id)

/** The newest wave that is not cancelled, else the newest: what the factory counts as the goal's current one. */
export function currentWaveOf(specification: SpecificationLine, nodeById: ReadonlyMap<string, WorkNode>): WorkNode | null {
  const waves = waveIdsOf(specification).flatMap((id) => nodeById.get(id) ?? [])
  return waves.findLast(({ state }) => state !== "cancelled") ?? waves.at(-1) ?? null
}

export function planGoals(card: PlanCard, work: WorkGraph, factsById: ReadonlyMap<string, NodeFacts>): Goal[] {
  const waves = work.nodes.filter(({ parent }) => parent === card.id)
  const waveById = new Map(waves.map((wave) => [wave.id, wave]))
  const specified = card.specifications.map((specification): Goal => {
    const wave = currentWaveOf(specification, waveById)
    return {
      id: specification.specification.id,
      ids: [specification.specification.id, ...waveIdsOf(specification)],
      title: shortTitle({ kind: "wave", title: specification.specification.title ?? "" }),
      specification, wave,
      look: wave ? nodeLook(wave, factsById) : specification.look,
    }
  })
  const specifiedWaveIds = new Set(card.specifications.flatMap(waveIdsOf))
  const unspecified = waves.filter(({ id }) => !specifiedWaveIds.has(id))
    .map((wave): Goal => ({ id: wave.id, ids: [wave.id], title: shortTitle(wave), specification: null, wave, look: nodeLook(wave, factsById) }))
  return byLook([...specified, ...unspecified], ({ look }) => look)
}

export function byLook<Item>(items: readonly Item[], lookOf: (item: Item) => StateLook): Item[] {
  const rank = (item: Item) => TONE_ORDER.indexOf(lookOf(item).tone)
  return items.toSorted((first, second) => rank(first) - rank(second))
}

/** Whether `id` names the goal or a task of its waves. */
export const isPartOfGoal = ({ ids }: Goal, id: string, nodeById: ReadonlyMap<string, WorkNode>): boolean =>
  ids.includes(id) || ids.includes(nodeById.get(id)?.parent ?? "")
