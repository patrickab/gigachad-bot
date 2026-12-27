// Tests of a node's details: the links it shows, what is said of unknown figures, and the ways to other nodes and to agents.
// - One test compares the details with the real cards of the drawing surface
import { useState } from "react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import type { BrainstormGraphNode } from "@/lib/domain/brainstorm"
import type { WorkNode, WorkState } from "agent-factory/answers"

// No WebAssembly here: the real surface's connections stay unrouted
vi.mock("@/lib/domain/edgeRouting", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/domain/edgeRouting")>(),
  loadRouter: () => Promise.resolve(false),
}))

import { AgentWindowContext } from "../../agentWindow"
import { PlanGraphDetails } from "../PlanGraphDetails"
import { PlanGraphSurface } from "../PlanGraphSurface"
import { nodeFacts } from "../planGraphModel"

const plan = (id: string, fields: Partial<WorkNode> = {}): WorkNode => ({
  kind: "plan", id, title: `Title of ${id}`, state: "draft", why: null, progress: null, parent: null, after: [], actions: [], ...fields,
})
const LINKED_PLAN = plan("plan-3", {
  after: [{ id: "plan-1", reason: "needs its: schema", fulfilled: true }, { id: "plan-2", reason: null, fulfilled: false }],
})
const NODES = [plan("plan-1", { state: "done" }), plan("plan-2"), LINKED_PLAN, plan("plan-4")]

/** The details of one node at a time, with the ways between them. */
function Details({ nodes, graphNodes, firstId }: { nodes: WorkNode[]; graphNodes: BrainstormGraphNode[]; firstId: string }) {
  const [id, setId] = useState(firstId)
  return <>
    {nodes.map((node) => <button key={node.id} type="button" onClick={() => setId(node.id)}>{`Card ${node.id}`}</button>)}
    <section aria-label="Details">
      <PlanGraphDetails work={{ nodes }} node={nodes.find((node) => node.id === id)!} factsById={nodeFacts({ nodes }, graphNodes)} nowMs={0} onSelect={setId} renderDecisions={() => null} />
    </section>
  </>
}

const details = () => screen.getByRole("region", { name: "Details" })
const select = (id: string) => fireEvent.click(screen.getByRole("button", { name: `Card ${id}` }))

/** Shows the details of `node` among the plans. */
function renderDetails(node: WorkNode, { graphNodes = [], others = [] }: { graphNodes?: BrainstormGraphNode[]; others?: WorkNode[] } = {}) {
  const nodes = NODES.some(({ id }) => id === node.id) ? NODES.map((other) => (other.id === node.id ? node : other)) : [...NODES, ...others, node]
  const openAgentWindow = vi.fn()
  render(<AgentWindowContext.Provider value={openAgentWindow}><Details nodes={nodes} graphNodes={graphNodes} firstId={node.id} /></AgentWindowContext.Provider>)
  return { openAgentWindow }
}

const linkRows = () => within(screen.getByRole("list", { name: "Waits for" })).getAllByRole("listitem").map((row) => row.textContent)
const figure = (label: string) => within(details()).getByText(label).nextElementSibling?.textContent

beforeEach(() => {
  vi.stubGlobal("ResizeObserver", class { observe() {} unobserve() {} disconnect() {} })
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe("PlanGraphDetails", () => {
  it("names a wave of another plan together with its plan, in both directions", () => {
    const wave = (id: string, parent: string, after: WorkNode["after"] = []) => plan(id, { kind: "wave", state: "waiting", parent, after })
    const link = (id: string) => ({ id, reason: null, fulfilled: false })
    renderDetails(wave("dependent", "plan-3", [link("foreign"), link("sibling")]), {
      others: [wave("foreign", "plan-1"), wave("sibling", "plan-3")],
    })
    expect(linkRows()).toEqual([expect.stringMatching(/Title of foreign.*Title of plan-1/), expect.not.stringContaining("plan-3")])

    select("foreign")
    expect(screen.getByRole("list", { name: "Needed by" })).toHaveTextContent(/Title of dependent.*Title of plan-3/)
  })

  it("shows an unknown state as text", () => {
    renderDetails(plan("plan-3", { state: "paused" as WorkState }))
    expect(screen.getByText("paused")).toBeInTheDocument()
  })

  it("leads to a linked card and stays open", () => {
    renderDetails(LINKED_PLAN)
    fireEvent.click(within(screen.getByRole("list", { name: "Waits for" })).getByRole("button", { name: /^Not fulfilled Title of plan-2/ }))
    expect(within(details()).getByRole("heading", { name: "Title of plan-2" })).toBeInTheDocument()
    expect(within(screen.getByRole("list", { name: "Needed by" })).getByRole("button", { name: /Title of plan-3/ })).toBeInTheDocument()
  })

  it("names the stuck plan another stuck plan waits behind, as a link to it", () => {
    renderDetails(plan("plan-5", { state: "stuck", after: [{ id: "plan-6", reason: null, fulfilled: false }] }), {
      others: [plan("plan-6", { state: "stuck", why: "its landing failed" })],
    })
    fireEvent.click(within(screen.getByRole("list", { name: "Held up by" })).getByRole("button", { name: /Title of plan-6/ }))
    expect(within(details()).getByRole("heading", { name: "Title of plan-6" })).toBeInTheDocument()
    expect(screen.queryByRole("list", { name: "Held up by" })).toBeNull()
  })

  it("names a plan as its card does: only the cause of a chain of stuck plans reads Blocked, and the others lead to it", () => {
    const stuck = (id: string, awaitedId?: string) =>
      plan(id, { state: "stuck", after: awaitedId ? [{ id: awaitedId, reason: null, fulfilled: false }] : [] })
    const chain = [stuck("cause"), stuck("behind", "cause"), stuck("last", "behind")]
    const stateWords = /Blocked|Waits, then starts/
    const wordsIn = (element: Element | null | undefined) => element?.textContent?.match(stateWords)?.[0]

    vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockReturnValue(800)
    vi.spyOn(HTMLElement.prototype, "offsetHeight", "get").mockReturnValue(600)
    render(<PlanGraphSurface work={{ nodes: chain }} shownPlanIds={new Set(chain.map(({ id }) => id))} factsById={nodeFacts({ nodes: chain }, [])}
      nowMs={0} selectedId={null} onSelect={() => {}} />)
    const cardWords = (id: string) => wordsIn(screen.getByText(`Title of ${id}`).closest("button"))
    expect(["cause", "behind", "last"].map(cardWords)).toEqual(["Blocked", "Waits, then starts", "Waits, then starts"])
    cleanup()

    renderDetails(chain[1], { others: [chain[0], chain[2]] })
    const detailsWords = () => wordsIn(within(details()).getByRole("heading", { name: /^Title of/ }).nextElementSibling)
    const rowWords = (list: string) => wordsIn(screen.getByRole("list", { name: list }))
    expect([detailsWords(), rowWords("Waits for"), rowWords("Needed by")]).toEqual(["Waits, then starts", "Blocked", "Waits, then starts"])

    select("last")
    expect([detailsWords(), rowWords("Waits for"), rowWords("Held up by")]).toEqual(["Waits, then starts", "Waits, then starts", "Blocked"])
    expect(within(screen.getByRole("list", { name: "Held up by" })).getByRole("button", { name: /Title of cause/ })).toBeInTheDocument()

    select("cause")
    expect([detailsWords(), rowWords("Needed by")]).toEqual(["Blocked", "Waits, then starts"])
  })

  it.each<{ state: WorkState; runTime: string }>([
    { state: "running", runTime: "unknown" }, { state: "done", runTime: "unknown" }, { state: "waiting", runTime: "not started" },
    { state: "parked", runTime: "not started" },
  ])("names the figures of a $state plan the factory does not know", ({ state, runTime }) => {
    renderDetails(plan("plan-3", { state }))
    expect([figure("Run time"), figure("Cost")]).toEqual([runTime, "unknown"])
  })

  it("calls the run time of an ended plan unknown while only its start is known", () => {
    const graphNode: BrainstormGraphNode = {
      kind: "plan", id: "plan-3", title: "", state: null, status: "landed", cost: 1.5, tokens: null, from: [], missing: [], needsOwner: false,
      span: { start: "2026-01-01T10:00:00Z", end: null },
    }
    renderDetails(plan("plan-3", { state: "done" }), { graphNodes: [graphNode] })
    expect([figure("Run time"), figure("Cost")]).toEqual(["unknown", "$1.50"])
  })

  it("lists the agent at work apart, a few ended ones, the rest on demand, each opening its window", () => {
    const agentNode = (name: string, end: string | null): BrainstormGraphNode => ({
      kind: "agent", id: name, title: name, state: null, status: "building", cost: null, tokens: null, from: ["task-1"], missing: [], needsOwner: false,
      agent: { handle: `coder:${name}`, role: "coder", tier: "big", model: null, thinking: null, cacheShare: null, sessionIds: [] },
      span: { start: "2026-01-01T10:00:00Z", end },
    })
    const endedAgents = Array.from({ length: 12 }, (_, index) => agentNode(`ended-${index}`, "2026-01-01T11:00:00Z"))
    const { openAgentWindow } = renderDetails(plan("task-1", { kind: "task", state: "running", parent: "plan-1" }), {
      graphNodes: [...endedAgents, agentNode("active", null)],
    })
    expect(figure("Agents at work")).toBe("1 coder")
    fireEvent.click(within(screen.getByRole("list", { name: "Working on it" })).getByRole("button"))
    expect(openAgentWindow).toHaveBeenCalledWith("coder:active")

    const endedCount = () => within(screen.getByRole("list", { name: "Worked on it" })).getAllByRole("button").length
    expect(endedCount()).toBeLessThan(endedAgents.length)
    fireEvent.click(screen.getByRole("button", { name: /^Show \d+ more$/ }))
    expect(endedCount()).toBe(endedAgents.length)
  })
})
