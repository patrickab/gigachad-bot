// The plan graph's model over a `work` of the contract's shape: visibility, folding, chains, relations and links.
import { describe, expect, it } from "vitest"
import type { WorkGraph, WorkLink, WorkNode } from "agent-factory/answers"
import type { BrainstormGraphNode } from "@/lib/domain/brainstorm"
import type { DecisionItem } from "../../decideInbox"
import {
  cardSummary, chainOf, figuresOf, type GraphView, nodeFacts, type NodeFacts, nodeLook, offeredActions, planCounts, relationsOf, shortTitle, stateLook, visibleGraph, waitLabel,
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
  ({ shownPlanIds: new Set(PLAN_IDS), openIds: new Set(openIds), areEndedShown: false, areParkedShown: false, ...changes })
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

  it("draws and counts a parked plan only on request, and only then does it keep the ended plan it links to", () => {
    const work = { nodes: [plan("ended", "done"), plan("aside", "parked", [link("ended", true)])] }
    const scope = { shownPlanIds: new Set(["ended", "aside"]) }
    expect(cardIds(view([], scope), work)).toEqual([])
    expect(cardIds(view([], { ...scope, areParkedShown: true }), work)).toEqual(["ended", "aside"])
    const counts = [false, true].map((areParkedShown) => visibleGraph(work, view([], { ...scope, areParkedShown })))
    expect(counts.map(({ parkedPlanCount, endedPlanCount }) => [parkedPlanCount, endedPlanCount])).toEqual([[1, 1], [1, 0]])
    expect(planCounts(work, scope.shownPlanIds)).toEqual([])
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

describe("links across plans", () => {
  /** `ui` waits for `api` through its waves: `form` for `routes`, `page` for `form`; the plan's own link follows from these. */
  const CROSSING: WorkGraph = {
    nodes: [
      plan("api", "running"), plan("ui", "running", [link("api")]),
      wave("schema", "api", "done"), wave("routes", "api", "running", [link("schema", true)]), wave("docs", "api", "running"),
      wave("form", "ui", "waiting", [link("routes")]), wave("page", "ui", "waiting", [link("form")]), wave("theme", "ui", "running"),
    ],
  }
  const graphOf = (openIds: string[], shownPlanIds = ["api", "ui"]) =>
    visibleGraph(CROSSING, view(openIds, { shownPlanIds: new Set(shownPlanIds) }))

  it.each<[string, string[], string[]]>([
    ["between the waves of two open plans", ["api", "ui"], ["schema->routes", "routes->form", "form->page"]],
    ["from a closed plan's card to the wave", ["ui"], ["api->form", "form->page"]],
    ["from the wave to a closed plan's card", ["api"], ["routes->ui", "schema->routes"]],
    ["between two closed plans", [], ["api->ui"]],
  ])("are drawn once, %s", (_name, openIds, expected) => {
    expect(graphOf(openIds).connections.map(({ id }) => id).toSorted()).toEqual(expected.toSorted())
  })

  it("end at the card of an opened plan that is not loaded, though `work` holds the awaited wave", () => {
    const nodes = [plan("api", "done"), wave("routes", "api", "done"), plan("ui", "running"), wave("form", "ui", "running", [link("routes", true)])]
    const settled = { key: "k", span: null, tasksDone: 1, tasksTotal: 1, openPoints: 0, tokens: null, cost: null }
    const graph = visibleGraph({ nodes }, view(["api", "ui"], { shownPlanIds: new Set(["api", "ui"]), areEndedShown: true, settledPlans: { api: settled } }))
    expect(graph.connections.map(({ id }) => id)).toEqual(["api->form"])
    expect(graph.cards.find(({ id }) => id === "api")).toMatchObject({ isOpen: false, canOpen: true, isAwaitingPart: true })
  })

  it("are not drawn to a plan out of scope", () => {
    expect(graphOf(["ui"], ["ui"]).connections.map(({ id }) => id)).toEqual(["form->page"])
  })

  it("stay open and moving while one of the links a closed plan hides is", () => {
    const nodes = [
      plan("api", "running"), wave("merged", "api", "done"), wave("running", "api", "running"),
      plan("ui", "running"), wave("both", "ui", "waiting", [link("merged", true), link("running")]), wave("first", "ui", "running", [link("merged", true)]),
    ]
    const { connections } = visibleGraph({ nodes }, view(["ui"], { shownPlanIds: new Set(["api", "ui"]) }))
    expect(connections).toMatchObject([
      { source: "api", target: "both", parent: null, fulfilled: false, isMoving: true },
      { source: "api", target: "first", parent: null, fulfilled: true, isMoving: false },
    ])
  })

  it.each<[string, string[], string, string[], string[]]>([
    ["a wave's into the other plan, without that plan's other waves", ["api", "ui"], "page",
      ["api", "schema", "routes", "ui", "form", "page"], ["schema->routes", "routes->form", "form->page"]],
    ["a wave's to those waiting in the other plan", ["api", "ui"], "schema",
      ["api", "schema", "routes", "ui", "form", "page"], ["schema->routes", "routes->form", "form->page"]],
    ["a wave's up to a closed plan's card", ["ui"], "page", ["api", "ui", "form", "page"], ["api->form", "form->page"]],
    ["an open plan's through its waves", ["api", "ui"], "ui",
      ["api", "schema", "routes", "ui", "form", "page", "theme"], ["schema->routes", "routes->form"]],
  ])("carry the chain: %s", (_name, openIds, id, expectedCards, expectedConnections) => {
    const chain = chainOf(graphOf(openIds), id)
    expect([...chain.cardIds].toSorted()).toEqual(expectedCards.toSorted())
    expect([...chain.connectionIds].toSorted()).toEqual(expectedConnections.toSorted())
  })

  it("name the other plan of a linked wave, not the wave's own", () => {
    const { waitsFor, neededBy } = relationsOf(CROSSING, "form")
    expect(waitsFor).toMatchObject([{ node: { id: "routes" }, otherPlan: { id: "api" } }])
    expect(neededBy).toMatchObject([{ node: { id: "page" }, otherPlan: null }])
    expect(relationsOf(CROSSING, "ui").waitsFor).toMatchObject([{ node: { id: "api" }, otherPlan: null }])
  })
})

it("offers no editing of links, also when an earlier release names it", () => {
  expect(offeredActions({ ...plan("draft", "draft"), actions: ["approve", "edit_links", "park"] })).toEqual(["approve", "park"])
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
    ["draft", "waiting"], ["stuck", "blocked"], ["waiting", "waiting"], ["ready", "waiting"], ["running", "running"], ["done", "done"],
    ["cancelled", "quiet"],
  ])("%s has the tone %s", (state, tone) => {
    expect(stateLook(state).tone).toBe(tone)
  })
  it.each(["paused", "constructor"])("shows the unknown state %s as its own text", (state) => {
    expect(stateLook(state)).toEqual({ label: state, tone: "quiet" })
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
    expect(figuresOf(facts.get("running"), 66 * 60_000)).toEqual(["2 agents", "1h 5m", "$12.50"])
  })
  it("counts the tasks of a running wave into its plan's share", () => {
    expect(facts.get("running")?.doneShare).toBeCloseTo(1.5 / 4)
  })
  it("names the phase of a running wave only", () => {
    expect([facts.get("active")?.phase, facts.get("merged")?.phase]).toEqual(["In review", null])
  })
  it("gives no run time to ended work whose end is unknown", () => {
    expect(figuresOf(facts.get("running"), null)).toEqual(["2 agents", "$12.50"])
  })
  it("sums a running plan up by the phase of its one running wave, that wave and its share", () => {
    expect(cardSummary(work.nodes[0], facts, new Map(), 66 * 60_000)).toEqual({
      label: "In review", tone: "review", issueTone: null, detail: "Active", progress: "37%", doneShare: 1.5 / 4, figures: "2 agents · 1h 5m · $12.50",
    })
  })
  it("names the direct parts that run", () => {
    expect(["running", "active", "busy"].map((id) => facts.get(id)?.runningParts.map((part) => part.id))).toEqual([["active"], ["busy"], []])
  })

  describe("agents", () => {
    const agent = (role: "architect" | "orchestrator" | "coder" | "scout", handle: string, from: string[], start: number, end: number | null) =>
      graphNode("agent", handle, {
        from, span: { start: at(start), end: end === null ? null : at(end) },
        agent: { role, tier: "big", model: null, thinking: null, cacheShare: null, handle, sessionIds: [] },
      })
    const agentFacts = nodeFacts(work, [
      agent("architect", "architect", ["merged", "active"], 1, null),
      agent("orchestrator", "orchestrator", ["active"], 2, null),
      agent("scout", "early-scout", ["busy"], 3, 4),
      agent("scout", "late-scout", ["busy"], 5, 6),
      agent("coder", "coder", ["busy"], 2, null),
      agent("scout", "working-scout", ["busy"], 3, null),
    ])

    it("count by role at every holder, adding up to the agent count", () => {
      const rolesOf = (id: string) => Object.fromEntries(agentFacts.get(id)?.activeRoles ?? [])
      expect(rolesOf("running")).toEqual({ architect: 1, orchestrator: 1, coder: 1, scout: 1 })
      expect(rolesOf("active")).toEqual({ orchestrator: 1, coder: 1, scout: 1 })
      expect(rolesOf("merged")).toEqual({})
      for (const { activeRoles, agentCount } of agentFacts.values()) {
        expect([...activeRoles.values()].reduce((sum, count) => sum + count, 0)).toBe(agentCount)
      }
    })
    it("are listed at their own node only, those at work first, then the latest", () => {
      const handlesOf = (id: string) => agentFacts.get(id)?.agents.map(({ handle }) => handle)
      expect(handlesOf("busy")).toEqual(["working-scout", "coder", "late-scout", "early-scout"])
      expect(["running", "merged", "active"].map(handlesOf)).toEqual([["architect"], [], ["orchestrator"]])
      expect(agentFacts.get("busy")?.agents[2]).toMatchObject({ role: "scout", startedAtMs: 5 * 60_000, endedAtMs: 6 * 60_000 })
    })
  })
})

describe("issues", () => {
  const decision: DecisionItem = { kind: "planApproval", id: "decision", planId: "", title: "", context: "", at: "", text: "" }
  const decisionsAt = (...ids: string[]) => new Map(ids.map((id) => [id, [decision]]))
  const issuesOf = (facts: ReadonlyMap<string, NodeFacts>, id: string) => facts.get(id)?.issues.map(({ node, kind }) => `${kind} ${node.id}`)

  it("reach every holder once, decisions first", () => {
    const work = { nodes: [
      plan("p", "running"), wave("w", "p", "running"), wave("other", "p", "running"), task("blocked", "w", "stuck"), task("asking", "w", "stuck"),
    ] }
    const facts = nodeFacts(work, [], decisionsAt("asking", "other"))
    const waveIssues = ["decision asking", "blocked blocked", "blocked asking"]
    expect(issuesOf(facts, "w")).toEqual(waveIssues)
    expect(issuesOf(facts, "p")).toEqual(["decision asking", "decision other", ...waveIssues.slice(1)])
    expect(["p", "w", "asking"].map((id) => facts.get(id)?.decisions.length)).toEqual([0, 0, 1])
  })

  it.each<[string, WorkNode[], string[]]>([
    ["one for a chain behind a stuck node", [task("a", "p", "stuck"), task("b", "p", "stuck", [link("a")]), task("c", "p", "stuck", [link("b")])], ["blocked a"]],
    ["the node behind a cancelled one", [task("a", "p", "cancelled"), task("b", "p", "stuck", [link("a")]), task("c", "p", "stuck", [link("b")])], ["blocked b"]],
    ["a node behind a cancelled and a stuck one",
      [task("a", "p", "stuck"), task("b", "p", "cancelled"), task("c", "p", "stuck", [link("a"), link("b")])], ["blocked a", "blocked c"]],
    ["a node stuck after its fulfilled link", [task("a", "p", "stuck"), task("b", "p", "stuck", [link("a", true)])], ["blocked a", "blocked b"]],
  ])("are %s", (_name, tasks, expected) => {
    expect(issuesOf(nodeFacts({ nodes: [plan("p", "running"), ...tasks] }, []), "p")).toEqual(expected)
  })

  it.each(["done", "cancelled"] as const)("are none for a %s node, whatever is below it", (state) => {
    const work = { nodes: [plan("p", "running"), wave("w", "p", state), task("t", "w", "stuck")] }
    const facts = nodeFacts(work, [], decisionsAt("w"))
    expect(["p", "w"].map((id) => issuesOf(facts, id))).toEqual([[], []])
  })

  it("put each plan in one count, a decision before a block before the state", () => {
    const work = { nodes: [
      plan("draft", "draft"), plan("unplanned", "draft"), plan("both", "running"), task("both-task", "both", "stuck"), plan("failing", "running"), task("failing-task", "failing", "stuck"),
      plan("stuck", "stuck"), plan("behind", "stuck", [link("stuck")]), plan("fine", "running"), plan("ended", "done"),
    ] }
    const planIds = new Set(work.nodes.filter(({ kind }) => kind === "plan").map(({ id }) => id))
    const counts = planCounts(work, planIds, nodeFacts(work, [], decisionsAt("draft", "both")))
    expect(counts.map(({ label, planIds: ids }) => [label, ids])).toEqual([
      ["need you", ["draft", "both"]], ["blocked", ["failing", "stuck"]], ["running", ["fine"]], ["waiting", ["unplanned", "behind"]],
    ])
  })

  const question = { kind: "brainstormQuestion", title: "Which library?" } as DecisionItem
  it.each<[string, DecisionItem[], string, string[]]>([
    ["without an open decision", [], "Being planned", []],
    ["to approve", [decision], "Needs your approval", ["decision draft"]],
    ["with an open question", [question], "Needs your decision", ["decision draft"]],
    ["to approve with an open question", [question, decision], "Needs your approval", ["decision draft"]],
  ])("ask the owner about a draft plan only as the Decide inbox does: %s", (_name, decisions, label, issues) => {
    const draft = plan("draft", "draft")
    const facts = nodeFacts({ nodes: [draft] }, [], new Map([["draft", decisions]]))
    expect(nodeLook(draft, facts).label).toBe(label)
    expect(issuesOf(facts, "draft")).toEqual(issues)
  })
})

describe("words and tone of work under way and waiting", () => {
  const graphWave = (state: string): BrainstormGraphNode =>
    ({ kind: "wave", id: "wave", title: "wave", state, status: "building", cost: null, tokens: null, from: [], missing: [], needsOwner: false })
  /** A running plan with one wave and its task, as each of the three reads. */
  const looks = (waveChanges: Partial<WorkNode>, taskState: WorkNode["state"], stage = "building") => {
    const work = { nodes: [
      plan("plan", "running"), { ...wave("wave", "plan", "running"), ...waveChanges }, task("task", "wave", taskState),
    ] }
    const facts = nodeFacts(work, [graphWave(stage)])
    return work.nodes.map((node) => {
      const { label, tone } = nodeLook(node, facts)
      return `${label} (${tone})`
    })
  }
  const NOT_YET = "Waits, then starts (waiting)"
  const waitingOn = (waitingFor: string): Partial<WorkNode> => ({ state: "waiting", waitingFor: waitingFor as WorkNode["waitingFor"] })

  it.each<[string, Partial<WorkNode>, WorkNode["state"], string, string[]]>([
    ["building", {}, "running", "building", ["Building (running)", "Building (running)", "Running (running)"]],
    ["review", {}, "done", "reviewing", ["In review (review)", "In review (review)", "Finished (done)"]],
    ["merging", {}, "done", "merging", ["Merging (merging)", "Merging (merging)", "Finished (done)"]],
    ["a gate proof", waitingOn("proof"), "waiting", "building", ["Waits for gate proof (waiting)", "Waits for gate proof (waiting)", NOT_YET]],
    ["cores", waitingOn("cores"), "waiting", "building", ["Waits for cores (waiting)", "Waits for cores (waiting)", NOT_YET]],
    ["a work folder", waitingOn("pi-slot"), "done", "reviewing", ["Waits for work folder (waiting)", "Waits for work folder (waiting)", "Finished (done)"]],
    ["a dependency", { state: "waiting" }, "waiting", "building", ["Waiting (waiting)", NOT_YET, NOT_YET]],
    ["an unknown reason", waitingOn("moon"), "waiting", "building", ["Waiting (waiting)", NOT_YET, NOT_YET]],
  ])("of a plan, its wave and task: %s", (_name, waveChanges, taskState, stage, expected) => {
    expect(looks(waveChanges, taskState, stage)).toEqual(expected)
  })

  it("speaks an unknown reason with the factory's sentence, on the wave and its plan", () => {
    const work = { nodes: [plan("plan", "running"), { ...wave("wave", "plan", "waiting"), ...waitingOn("moon"), why: "waits for the moon" }] }
    const facts = nodeFacts(work, [])
    const nodeById = new Map(work.nodes.map((node) => [node.id, node]))
    expect(work.nodes.map((node) => cardSummary(node, facts, nodeById, 0).detail)).toEqual(["waits for the moon", "waits for the moon"])
  })

  it("keeps the plan running while an agent of its own works", () => {
    const work = { nodes: [plan("plan", "running"), wave("wave", "plan", "waiting")] }
    const architect: BrainstormGraphNode = {
      ...graphWave("building"), kind: "agent", id: "architect", from: ["plan"], span: { start: new Date(0).toISOString(), end: null },
    }
    expect(nodeLook(work.nodes[0], nodeFacts(work, [architect])).tone).toBe("running")
  })

  it("names a parked plan as what a plan waits for, before its other dependencies", () => {
    const nodes = [plan("busy", "running"), plan("aside", "parked"), plan("next", "waiting", [link("busy"), link("aside")])]
    expect(waitLabel(nodes[2], new Map(nodes.map((node) => [node.id, node])))).toBe("After parked aside +1")
  })
})

it("orders shown ended plans by their end, the latest first, behind all others", () => {
  const work: WorkGraph = { nodes: [plan("old", "done"), plan("new", "done"), plan("current", "running")] }
  const span = (minute: number): NodeFacts => ({
    phase: null, agentCount: 0, startedAtMs: 0, endedAtMs: minute, cost: null, doneShare: null,
    activeRoles: new Map(), agents: [], runningParts: [], issues: [], decisions: [],
  })
  const factsById = new Map([["old", span(1)], ["new", span(2)]])
  expect(cardIds({ shownPlanIds: new Set(["old", "new", "current"]), openIds: new Set(), areEndedShown: true, areParkedShown: false, factsById }, work))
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

describe("cardSummary", () => {
  const question = { kind: "structuredAsk", title: "Which library?" } as DecisionItem
  const nodes = [
    plan("open", "running"), wave("asking", "open", "running"), { ...task("broken", "asking", "stuck"), why: "its gate fails" },
    { ...task("behind", "asking", "stuck", [link("broken")]), why: "it waits for broken" },
    plan("new", "draft"), plan("later", "waiting", [link("open"), link("new")]),
  ]
  const nodeById = new Map(nodes.map((node) => [node.id, node]))
  const factsById = nodeFacts({ nodes }, [], new Map([["asking", [question]]]))

  it.each([
    ["open", "owner", "Needs you: Asking +1"],
    ["asking", "owner", "Needs you: Which library? +1"],
    ["broken", null, "its gate fails"],
    ["behind", null, "After Broken"],
    ["new", null, null],
    ["later", null, "After open +1"],
  ])("of %s tells what holds it or goes on", (id, issueTone, detail) => {
    expect(cardSummary(nodeById.get(id)!, factsById, nodeById, 0)).toMatchObject({ issueTone, detail })
  })
  it("calls only the cause blocked, what is stuck behind it waits", () => {
    const tones = ["broken", "behind"].map((id) => cardSummary(nodeById.get(id)!, factsById, nodeById, 0).tone)
    expect(tones).toEqual(["blocked", "waiting"])
  })
})

it("counts the plans in scope by what they need, the owner's first", () => {
  const factsById = nodeFacts(WORK, [], new Map([["last", [{ kind: "planApproval" } as DecisionItem]]]))
  expect(planCounts(WORK, new Set(PLAN_IDS), factsById).map(({ label, planIds }) => [label, planIds]))
    .toEqual([["needs you", ["last"]], ["running", ["left"]], ["waiting", ["right", "join"]]])
})
