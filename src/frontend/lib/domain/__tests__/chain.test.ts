import { describe, expect, it } from "vitest"
import {
  chainGroups, concernsChain, markGroupSeen, NOTHING_SEEN, priorityEdits,
  type Chain, type ChainSeen, type InFactoryPlan,
} from "@/lib/domain/chain"
import type { FactoryPlan } from "@/lib/domain/factory"

const meta = (id: string, seq: number) => ({ id, seq, at: "2025-01-01T00:00:00Z", by: "owner" })
const list = (...priorities: number[]) => priorities.map((priority, index) => ({ id: `item-${index}`, priority }))

function applyEdits(items: { id: string; priority: number }[], edits: { id: string; priority: number }[]): string[] {
  const updated = items.map((item) => ({ ...item, priority: edits.find((edit) => edit.id === item.id)?.priority ?? item.priority }))
  return updated.sort((a, b) => b.priority - a.priority).map((item) => item.id)
}

describe("priorityEdits", () => {
  it.each([
    { name: "to the top", items: list(3, 2, 1), from: 2, to: 0, edits: [{ id: "item-2", priority: 4 }] },
    { name: "to the bottom", items: list(3, 2, 1), from: 0, to: 2, edits: [{ id: "item-0", priority: 0 }] },
    { name: "between distinct", items: list(3, 2, 1), from: 2, to: 1, edits: [{ id: "item-2", priority: 2.5 }] },
    {
      name: "between equal", items: list(0, 0, 0), from: 2, to: 1,
      edits: [{ id: "item-0", priority: 2 }, { id: "item-2", priority: 1 }],
    },
    { name: "own index", items: list(3, 2, 1), from: 1, to: 1, edits: [] },
    { name: "single item", items: list(0), from: 0, to: 0, edits: [] },
  ])("$name", ({ items, from, to, edits }) => {
    const result = priorityEdits(items, from, to)
    expect(result).toEqual(edits)
    const expected = items.map((item) => item.id)
    const [moved] = expected.splice(from, 1)
    expected.splice(to, 0, moved)
    expect(applyEdits(items, result)).toEqual(expected)
  })

  it.each([[0, 3], [-1, 0], [0, 1]])("throws for %i -> %i outside the list", (from, to) => {
    const items = from === 0 && to === 1 ? list(0) : list(3, 2, 1)
    expect(() => priorityEdits(items, from, to)).toThrow(RangeError)
  })
})

const chain: Chain = {
  repo: "repo",
  store: "repo/chain",
  logs: {
    idea: { seq: 2, items: [{ ...meta("idea-1", 1), title: "A", text: "", priority: 1 }, { ...meta("idea-2", 2), title: "B", text: "", priority: 0 }] },
    point: {
      seq: 5,
      items: [
        { ...meta("point-1", 5), title: "open", text: "", idea: ["idea-2", "idea-9"], state: "open" },
        { ...meta("point-2", 3), title: "closed", text: "", idea: [], state: "closed" },
      ],
    },
    decision: { seq: 4, items: [{ ...meta("decision-1", 4), title: "D", text: "", closes_points: ["point-2"], priority: 0 }] },
    plan: { seq: 6, items: [{ ...meta("plan-1", 6), plan_name: "alpha", approved: "yes", priority: 0 }] },
    specification: {
      seq: 9,
      items: ["alpha", "beta", "alpha"].map((plan_name, index) => ({
        ...meta(`specification-${index + 1}`, 7 + index), plan_name, title: `S${index + 1}`,
        today: [], requirements: [], constraints: [], priority: 0,
      })),
    },
  },
}
const inFactory: InFactoryPlan[] = [{ plan: chain.logs.plan.items[0], factory: {} as FactoryPlan }]

describe("chainGroups", () => {
  const seen: ChainSeen = { logs: { idea: 2, point: 0, decision: 4, plan: 6, specification: 9 }, factory: ["alpha"] }

  it("resolves refs and flags only unseen groups", () => {
    const groups = chainGroups(chain, inFactory, seen)
    expect(groups.discuss.items.map((point) => [point.id, point.ideas.map((idea) => idea.id)])).toEqual([["point-1", ["idea-2"]]])
    expect(groups.decisions.items[0].closedPoints.map((point) => point.id)).toEqual(["point-2"])
    expect(groups.plans.items[0].specifications.map((spec) => spec.id)).toEqual(["specification-1", "specification-3"])
    expect(groups.factory.items).toEqual(inFactory)
    const flagged = (g: typeof groups) => Object.entries(g).filter(([, group]) => group.hasNew).map(([key]) => key)
    expect(flagged(groups)).toEqual(["discuss"])
    expect(flagged(chainGroups(chain, inFactory, markGroupSeen(seen, "discuss", chain, inFactory)))).toEqual([])
    expect(flagged(chainGroups(chain, inFactory, NOTHING_SEEN))).toEqual(["ideas", "discuss", "decisions", "plans", "factory"])
  })
})

describe("concernsChain", () => {
  it.each([
    [{ type: "sessions_changed", sessionPaths: ["/root/repo/chain/run/idea.jsonl"] }, true],
    [{ type: "sessions_changed", sessionPaths: ["/home/x/.pi/sessions/a.jsonl"] }, false],
    [{ type: "sessions_changed", sessionPaths: [] }, true],
    [{ type: "other" }, false],
  ])("%j -> %s", (event, expected) => {
    expect(concernsChain(event, "repo/chain")).toBe(expected)
  })
})
