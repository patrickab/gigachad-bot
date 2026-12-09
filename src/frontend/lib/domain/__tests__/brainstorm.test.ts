import { describe, expect, it } from "vitest"
import {
  BRAINSTORM_RECORDS, concernsBrainstorm, graphCards, openCards, orderTopLevel, planStore, statusCounts, type GraphCard, type GraphNode, type GraphStatus,
} from "@/lib/domain/brainstorm"

/** A record node takes `stateOrStatus` as its status (its state is null), a wave or task as its state. */
const node = (kind: GraphNode["kind"], id: string, stateOrStatus: string, from: string[] = []): GraphNode => {
  const isRecord = (BRAINSTORM_RECORDS as readonly string[]).includes(kind)
  const state = isRecord ? null : stateOrStatus
  const status = isRecord ? stateOrStatus as GraphStatus : "decided"
  return { kind, id, title: id, state, cost: 0, tokens: { input: 0, output: 0 }, status, needsOwner: false, from, missing: [] }
}
const rootsOf = (nodes: GraphNode[]) => nodes.filter((entry) => entry.from.length === 0).map((entry) => entry.id)

function allCards(cards: readonly GraphCard[]): GraphCard[] {
  return cards.flatMap((card) => [card, ...allCards(card.children)])
}
const shape = (card: GraphCard): unknown => ({ [card.node.id]: card.children.map(shape) })

describe("graphCards", () => {
  it("repeats a node under every parent with distinct keys and nests waves and tasks", () => {
    const nodes = [
      node("idea", "i1", "open"), node("idea", "i2", "open"), node("question", "q1", "open", ["i1", "i2"]),
      node("plan", "p1", "building"), node("wave", "w1", "building", ["p1"]), node("task", "t1", "running", ["w1"]),
    ]
    const cards = graphCards({ nodes, roots: rootsOf(nodes) })
    expect(cards.map(shape)).toEqual([{ i1: [{ q1: [] }] }, { i2: [{ q1: [] }] }, { p1: [{ w1: [{ t1: [] }] }] }])
    const keys = allCards(cards).map((card) => card.key)
    expect(new Set(keys).size).toBe(keys.length)
    expect(keys).toContain("i1/q1")
    expect(keys).toContain("i2/q1")
  })

  it("stops at cycles and lists nodes no root reaches once as top-level cards", () => {
    const nodes = [
      node("idea", "r", "open"), node("idea", "a", "open", ["r", "b"]), node("idea", "b", "open", ["a"]),
      node("idea", "x", "open", ["y"]), node("idea", "y", "open", ["x"]),
    ]
    const cards = graphCards({ nodes, roots: ["r"] })
    expect(cards.map(shape)).toEqual([{ r: [{ a: [{ b: [] }] }] }, { x: [{ y: [] }] }])
    for (const card of allCards(cards)) {
      const pathIds = card.key.split("/")
      expect(new Set(pathIds).size).toBe(pathIds.length)
    }
  })
})

describe("openCards", () => {
  it("drops finished subtrees and keeps an unfinished node with its open children", () => {
    const nodes = [
      node("plan", "p1", "landed"), node("wave", "w1", "merged", ["p1"]), node("task", "t1", "done", ["w1"]),
      node("idea", "i1", "planned"), node("question", "q1", "answered", ["i1"]), node("question", "q2", "open", ["i1"]),
    ]
    const open = openCards(graphCards({ nodes, roots: rootsOf(nodes) }))
    expect(open.map(shape)).toEqual([{ i1: [{ q2: [] }] }])
  })
})

describe("orderTopLevel and statusCounts", () => {
  const root = (id: string, status: GraphStatus, needsOwnerCount = 0): GraphCard =>
    ({ key: id, node: { ...node("idea", id, "open"), status, needsOwnerCount }, children: [] })
  const cards = [
    root("parked-asking", "parked", 1), root("landed", "landed"), root("decided", "decided"), root("planned", "planned"),
    root("building", "building"), root("open", "open"), root("planned-asking", "planned", 2), root("open-later", "open"),
  ]

  it("puts roots needing the owner first, then open, building, planned, decided, landed, and parked last", () => {
    expect(orderTopLevel(cards).map((card) => card.node.id)).toEqual([
      "planned-asking", "open", "open-later", "building", "planned", "decided", "landed", "parked-asking",
    ])
  })

  it("counts the cards per status", () => {
    expect(statusCounts(cards)).toEqual({ open: 2, decided: 1, planned: 2, building: 1, answered: 0, landed: 1, parked: 1 })
  })
})

describe("planStore", () => {
  it("names the plan store by the repository's directory", () => {
    expect(planStore({ repo: "/home/u/git/repo", store: "repo/brainstorm" }, "backlog")).toBe("repo/backlog")
  })
})

describe("concernsBrainstorm", () => {
  it.each([
    [{ type: "sessions_changed", sessionPaths: ["/root/repo/brainstorm/run/idea.jsonl"] }, true],
    [{ type: "sessions_changed", sessionPaths: ["/home/x/.pi/sessions/a.jsonl"] }, false],
    [{ type: "sessions_changed", sessionPaths: [] }, true],
    [{ type: "other" }, false],
  ])("%j -> %s", (event, expected) => {
    expect(concernsBrainstorm(event, "repo/brainstorm")).toBe(expected)
  })
})
