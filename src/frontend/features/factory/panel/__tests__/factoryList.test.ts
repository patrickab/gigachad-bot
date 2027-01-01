// @vitest-environment node
import { expect, it } from "vitest"
import type { OverviewCard, OverviewSectionKey } from "../brainstormOverview"
import { listGroups, type ListEntry } from "../factoryList"
import type { FastLaneCard } from "../fastLaneCards"

const LAST_LOOK_MS = 100
const LANDED_MS: Record<string, number | null> = { old: 50, atLastLook: 100, new: 150, newest: 300, taskNew: 200, undated: null }

const card = (id: string) => ({ kind: "plan", id }) as OverviewCard
const task = (id: string) => ({ id }) as FastLaneCard
const section = (key: OverviewSectionKey, ids: string[]) => ({ key, cards: ids.map(card) })
const idsOf = (entries: readonly ListEntry[]) => entries.map((entry) => entry.card.id)

it("splits what landed at the last look, newest first, joins the fast lane to its group and leaves out empty groups", () => {
  const groups = listGroups({
    sections: [section("building", ["built"]), section("landed", ["undated", "old", "new", "atLastLook", "newest"]), section("ideas", ["idea"])],
    fastLane: { building: [task("taskRunning")], landed: [task("taskNew")], parked: [task("taskCancelled")] },
    landedMsOf: (entry) => LANDED_MS[entry.card.id] ?? null, lastLookMs: LAST_LOOK_MS,
  })
  expect(groups.map(({ key, entries }) => [key, idsOf(entries)])).toEqual([
    ["building", ["built", "taskRunning"]],
    ["landed", ["newest", "taskNew", "new"]],
    ["earlier", ["atLastLook", "old", "undated"]],
    ["ideas", ["idea"]],
    ["parked", ["taskCancelled"]],
  ])
})
