// The groups of the factory's tree: which plan, idea or fast-lane task stands where, each once.
import type { OverviewCard, OverviewSection, OverviewSectionKey } from "./brainstormOverview"
import type { FastLaneCard, FastLaneSections } from "./fastLaneCards"

export type ListEntry = { kind: "card"; card: OverviewCard } | { kind: "fastLane"; card: FastLaneCard }
/** `earlier` landed before the owner last looked, or at an unknown time. */
export type GroupKey = OverviewSectionKey | "earlier"
export interface ListGroup { key: GroupKey; entries: ListEntry[] }

const GROUP_ORDER: readonly GroupKey[] = ["building", "next", "landed", "earlier", "ideas", "parked"]
const FAST_LANE_KEYS = ["building", "landed", "parked"] as const

/** `landedMsOf` is null for an entry whose landing time is unknown. Groups without entries are left out. */
export function listGroups({ sections, fastLane, landedMsOf, lastLookMs }: {
  sections: readonly OverviewSection[]
  fastLane: FastLaneSections
  landedMsOf: (entry: ListEntry) => number | null
  lastLookMs: number
}): ListGroup[] {
  const entriesByKey = new Map<GroupKey, ListEntry[]>(sections.map(({ key, cards }) => [key, cards.map((card) => ({ kind: "card", card }))]))
  for (const key of FAST_LANE_KEYS) {
    entriesByKey.set(key, [...(entriesByKey.get(key) ?? []), ...fastLane[key].map((card) => ({ kind: "fastLane" as const, card }))])
  }
  const timeOf = (entry: ListEntry) => landedMsOf(entry) ?? -Infinity
  const landed = (entriesByKey.get("landed") ?? []).toSorted((first, second) => timeOf(second) - timeOf(first))
  entriesByKey.set("landed", landed.filter((entry) => timeOf(entry) > lastLookMs))
  entriesByKey.set("earlier", landed.filter((entry) => timeOf(entry) <= lastLookMs))
  return GROUP_ORDER.flatMap((key) => {
    const entries = entriesByKey.get(key) ?? []
    return entries.length > 0 ? [{ key, entries }] : []
  })
}
