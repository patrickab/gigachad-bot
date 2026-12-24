// The plan graph's model over a `work` of the contract's shape: visibility, folding, chains, relations and links.
import { describe, expect, it } from "vitest"
import type { WorkGraph, WorkLink, WorkNode } from "agent-factory/answers"
import type { BrainstormGraphNode } from "@/lib/domain/brainstorm"
import {
  chainOf, figuresOf, type GraphView, linkCandidates, linkLines, nodeFacts, planCounts, relationsOf, shortTitle, stateLook, visibleGraph, waitLabel,
} from "../planGraphModel"

const link = (id: string, fulfilled = false, reason: string | null = null): WorkLink => ({ id, reason, fulfilled })
const plan = (id: string, state: WorkNode["state"], after: WorkLink[] = []): WorkNode =>
  ({ kind: "plan", id, title: id, state, why: null, progress: null, parent: null, after, actions: [] })
const wave = (id: string, parent: string, state: WorkNode["state"], after: WorkLink[] = []): WorkNode =>
  ({ ...plan(id, state, after), kind: "wave", parent })
const task = (id: string, parent: string, state: WorkNode["state"], after: WorkLink[] = []): WorkNode =>
  ({ ...plan(id, state, after), kind: "task", parent })

/**
 * Plans: base <- left, right <- join <- last (a branch and a join); oldest <- base; dropped alone.
 * Left holds waves w1 <- w2; w1 holds the tasks t1, t2 <- t3 and the unlinked t4.
 */
const WORK: WorkGraph = {
  nodes: [
    plan("oldest", "done"),
    plan("base", "done", [link("oldest", true)]),
    plan("dropped", "cancelled"),
    plan("left", "running", [link("base", true)]),
    plan("right", "waiting", [link("base", true, "needs its types")]),
    plan("join", "waiting", [link("left", false, "draws its cards"), link("right")]),
    plan("last", "draft", [link("join")]),
    wave("w1", "left", "running"),
    wave("w2", "left", "waiting", [link("w1")]),
    task("t1", "w1", "done"),
    task("t2", "w1", "running"),
    task("t3", "w1", "waiting", [link("t1", true), link("t2")]),
    task("t4", "w1", "running"),
  ],
}
const PLAN_IDS = ["oldest", "base", "dropped", "left", "right", "join", "last"]
const view = (openIds: string[] = [], changes: Partial<GraphView> = {}): GraphView =>
  ({ shownPlanIds: new Set(PLAN_IDS), openIds: new Set(openIds), areEndedShown: false, ...changes })
const cardIds = (graphView: GraphView, work = WORK) => visibleGraph(work, graphView).cards.map((card) => card.id)
const connectionIds = (graphView: GraphView) => visibleGraph(WORK, graphView).connections.map(({ source, target }) => [source, target])

describe("visibleGraph", () => {
  it.each<[string, GraphView, string[]]>([
    ["closed plans", view(), ["base", "left", "right", "join", "last"]],
    ["an open plan's waves", view(["left"]), ["base", "left", "w1", "w2", "right", "join", "last"]],
    ["an open wave's tasks", view(["left", "w1"]), ["base", "left", "w1", "t1", "t2", "t3", "t4", "w2", "right", "join", "last"]],
    ["an open wave in a closed plan", view(["w1"]), ["base", "left", "right", "join", "last"]],
    ["ended plans too, behind the others", view([], { areEndedShown: true }), ["base", "left", "right", "join", "last", "oldest", "dropped"]],
    ["only the plans in scope", view(["left"], { shownPlanIds: new Set(["left", "join"]) }), ["left", "w1", "w2", "join"]],
  ])("shows %s", (_name, graphView, expected) => {
    expect(cardIds(graphView)).toEqual(expected)
  })

  it("connects only visible cards, from the dependency to the waiting node", () => {
    expect(connectionIds(view(["left"], { shownPlanIds: new Set(["left", "join"]) }))).toEqual([["w1", "w2"], ["left", "join"]])
    expect(connectionIds(view())).toEqual([["base", "left"], ["base", "right"], ["left", "join"], ["right", "join"], ["join", "last"]])
  })

  it("moves a connection while its source runs and takes fulfilled from the link", () => {
    const { connections } = visibleGraph(WORK, view(["left", "w1"]))
    const facts = connections.filter(({ target }) => target === "t3")
      .map(({ source, parent, fulfilled, isMoving }) => ({ source, parent, fulfilled, isMoving }))
    expect(facts).toEqual([
      { source: "t1", parent: "w1", fulfilled: true, isMoving: false },
      { source: "t2", parent: "w1", fulfilled: false, isMoving: true },
    ])
    const reopened = { nodes: [plan("a", "running"), plan("b", "running", [link("a", true)])] }
    const [connection] = visibleGraph(reopened, view([], { shownPlanIds: new Set(["a", "b"]) })).connections
    expect(connection).toMatchObject({ fulfilled: true, isMoving: true })
  })

  it("lets only a card with children open", () => {
    const { cards } = visibleGraph(WORK, view(["left", "right"]))
    const openness = Object.fromEntries(cards.map((card) => [card.id, [card.canOpen, card.isOpen]]))
    expect(openness).toMatchObject({ left: [true, true], w1: [true, false], w2: [false, false], right: [false, false] })
  })

  it.each<[WorkNode["state"], boolean]>([
    ["draft", true], ["waiting", true], ["ready", true], ["stuck", true], ["running", false], ["done", false], ["cancelled", false],
  ])("a %s plan keeps the ended plan it links to: %s", (state, isKept) => {
    const work = { nodes: [plan("ended", "done"), plan("next", state, [link("ended", true)])] }
    const scope = { shownPlanIds: new Set(["ended", "next"]) }
    expect(cardIds(view([], scope), work).includes("ended")).toBe(isKept)
    expect(cardIds(view([], { shownPlanIds: new Set(["ended"]) }), work)).toEqual([])
  })

  it("counts the folded plans of the scope alike in both switch positions", () => {
    const counts = (changes: Partial<GraphView>) =>
      [false, true].map((areEndedShown) => visibleGraph(WORK, view([], { ...changes, areEndedShown })).endedPlanCount)
    expect(counts({})).toEqual([2, 2])
    expect(counts({ shownPlanIds: new Set(["dropped", "left"]) })).toEqual([1, 1])
  })
})

describe("chainOf", () => {
  const graph = visibleGraph(WORK, view(["left", "w1"], { areEndedShown: true }))
  const chain = (id: string) => {
    const { cardIds: ids, connectionIds: onPath } = chainOf(graph, id)
    const connections = graph.connections.filter((connection) => onPath.has(connection.id))
    return { cards: [...ids].toSorted(), connections: connections.map(({ source, target }) => `${source} ${target}`).toSorted() }
  }
  const LEFT_CONTENTS = ["w1", "w2", "t1", "t2", "t3", "t4"]

  it("follows a branch down to the join and beyond, with contents but not their connections", () => {
    expect(chain("base")).toEqual({
      cards: ["oldest", "base", "left", "right", "join", "last", ...LEFT_CONTENTS].toSorted(),
      connections: ["oldest base", "base left", "base right", "left join", "right join", "join last"].toSorted(),
    })
  })
  it("leaves out the other arm of the branch", () => {
    expect(chain("right")).toEqual({
      cards: ["oldest", "base", "right", "join", "last"].toSorted(),
      connections: ["oldest base", "base right", "right join", "join last"].toSorted(),
    })
  })
  it("leaves out a link that bypasses the card", () => {
    const bypass = { nodes: [plan("a", "running"), plan("b", "waiting", [link("a")]), plan("c", "waiting", [link("a"), link("b")])] }
    const bypassGraph = visibleGraph(bypass, view([], { shownPlanIds: new Set(["a", "b", "c"]) }))
    const bypassId = bypassGraph.connections.find(({ source, target }) => source === "a" && target === "c")?.id
    const { cardIds: ids, connectionIds: onPath } = chainOf(bypassGraph, "b")
    expect([ids.size, onPath.size, onPath.has(bypassId ?? "")]).toEqual([3, 2, false])
  })
  it("takes a task's holders without their other contents", () => {
    expect(chain("t1")).toEqual({ cards: ["left", "t1", "t3", "w1"], connections: ["t1 t3"] })
  })
  it("is empty for a card that is not visible", () => {
    expect(chain("gone")).toEqual({ cards: [], connections: [] })
  })
})

describe("relationsOf", () => {
  it("lists direct links both ways with their reasons", () => {
    const { waitsFor, neededBy } = relationsOf(WORK, "right")
    expect(waitsFor).toMatchObject([{ node: { id: "base" }, reason: "needs its types", fulfilled: true }])
    expect(neededBy).toMatchObject([{ node: { id: "join" }, reason: null, fulfilled: false }])
    expect(relationsOf(WORK, "left").neededBy).toMatchObject([{ node: { id: "join" }, reason: "draws its cards" }])
  })
})

describe("stateLook", () => {
  it.each([
    ["draft", "owner"], ["stuck", "owner"], ["waiting", "waiting"], ["ready", "waiting"], ["running", "running"], ["done", "done"],
    ["cancelled", "quiet"],
  ])("%s has the tone %s", (state, tone) => {
    expect(stateLook(state).tone).toBe(tone)
  })
  it.each(["paused", "constructor"])("shows the unknown state %s as its own text", (state) => {
    expect(stateLook(state)).toEqual({ label: state, tone: "quiet" })
  })
})

describe("linkCandidates", () => {
  it.each([
    ["base", []],
    ["right", ["oldest", "left"]],
    ["join", ["oldest", "base"]],
    ["last", ["oldest", "base", "left", "right"]],
  ])("of %s leave out itself, its links, its dependents and cancelled plans", (planId, expected) => {
    expect(linkCandidates(WORK, planId).map((node) => node.id)).toEqual(expected)
  })
})

describe("linkLines", () => {
  it("writes a reason as one trimmed line and leaves a blank one out", () => {
    const links = [
      { id: "plan-1", reason: null }, { id: "plan-2", reason: "  needs its\n  types " }, { id: "plan-3", reason: " \n " },
    ]
    expect(linkLines(links)).toEqual(["plan-1", "plan-2: needs its types", "plan-3"])
  })
})

describe("nodeFacts", () => {
  const graphNode = (kind: "plan" | "wave" | "task" | "agent", id: string, extra: Partial<BrainstormGraphNode> = {}): BrainstormGraphNode =>
    ({ kind, id, title: id, state: null, status: "building", cost: null, tokens: null, from: [], missing: [], needsOwner: false, ...extra })
  const at = (minute: number) => new Date(minute * 60_000).toISOString()
  const progress = (done: number, total: number) => ({ progress: { done, total } })
  const work: WorkGraph = {
    nodes: [
      { ...plan("running", "running"), ...progress(1, 4) },
      { ...wave("merged", "running", "done"), ...progress(2, 2) },
      { ...wave("active", "running", "running"), ...progress(1, 2) },
      task("busy", "active", "running"),
    ],
  }
  const facts = nodeFacts(work, [
    graphNode("plan", "running", { cost: 12.5 }),
    graphNode("wave", "merged", { span: { start: at(1), end: at(5) } }),
    graphNode("wave", "active", { state: "reviewing", span: { start: at(3), end: null } }),
    graphNode("agent", "coder", { from: ["busy"], span: { start: at(4), end: null } }),
    graphNode("agent", "architect", { from: ["active", "merged"], span: { start: at(4), end: null } }),
    graphNode("agent", "finished", { from: ["busy"], span: { start: at(3), end: at(4) } }),
  ])

  it("counts only the agents at work, also below the node", () => {
    expect(["running", "active", "busy", "merged"].map((id) => facts.get(id)?.agentCount)).toEqual([2, 2, 1, 0])
  })
  it("takes a plan's time from its waves and leaves it open while it runs", () => {
    expect(facts.get("running")).toMatchObject({ startedAtMs: 60_000, endedAtMs: null })
    expect(figuresOf(facts.get("running"), 66 * 60_000)).toEqual(["2 agents", "1h05m", "$12.50"])
  })
  it("counts the tasks of a running wave into its plan's share", () => {
    expect(facts.get("running")?.doneShare).toBeCloseTo(1.5 / 4)
  })
  it("names the phase of a running wave only", () => {
    expect([facts.get("active")?.phase, facts.get("merged")?.phase]).toEqual(["In review", null])
  })
})

it("orders shown ended plans by their end, the latest first, behind all others", () => {
  const work: WorkGraph = { nodes: [plan("old", "done"), plan("new", "done"), plan("current", "running")] }
  const span = (minute: number) => ({ phase: null, agentCount: 0, startedAtMs: 0, endedAtMs: minute, cost: null, doneShare: null })
  const factsById = new Map([["old", span(1)], ["new", span(2)]])
  expect(cardIds({ shownPlanIds: new Set(["old", "new", "current"]), openIds: new Set(), areEndedShown: true, factsById }, work))
    .toEqual(["current", "new", "old"])
})

it.each([
  ["wave", "machine-settings/specification-183: feat(settings): one file describes the machine", "One file describes the machine"],
  ["task", "fix: findings of review 1: the budget", "Findings of review 1: the budget"],
  ["task", "Write the docs", "Write the docs"],
  ["plan", "machine-settings", "machine-settings"],
] as const)("shortens the title of a %s: %s", (kind, title, expected) => {
  expect(shortTitle({ kind, title })).toBe(expected)
})

it("names what a waiting node still waits for", () => {
  const nodeById = new Map(WORK.nodes.map((node) => [node.id, node]))
  expect(["join", "w2", "right", "left"].map((id) => waitLabel(nodeById.get(id)!, nodeById))).toEqual(["After left +1", "After W1", null, null])
})

it("counts the plans in scope by what they need, the owner's first", () => {
  expect(planCounts(WORK, new Set(PLAN_IDS)).map(({ label, planIds }) => [label, planIds]))
    .toEqual([["needs you", ["last"]], ["running", ["left"]], ["waiting", ["right", "join"]]])
})
