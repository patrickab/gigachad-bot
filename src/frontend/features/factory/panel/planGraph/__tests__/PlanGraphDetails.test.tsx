// Tests of the selected card's details: which controls a node's `actions` bring, a refused change, the links it shows,
// what is said of unknown figures, and the ways to other cards and to agents.
// - Rendered through PlanGraph, which holds the lock and the refusal; only the drawing surface is faked (React Flow lays nothing out in jsdom),
//   but for the test that compares the details with the real cards
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import type { BrainstormGraphNode } from "@/lib/domain/brainstorm"
import type { WorkAction, WorkGraph, WorkNode, WorkState } from "agent-factory/answers"

vi.mock("../PlanGraphSurface", () => ({
  PlanGraphSurface: ({ work, onSelect }: { work: WorkGraph; onSelect: (id: string) => void }) => (
    <>{work.nodes.map(({ id }) => <button key={id} type="button" onClick={() => onSelect(id)}>{`Card ${id}`}</button>)}</>
  ),
}))
// No WebAssembly here: the real surface's connections stay unrouted
vi.mock("@/lib/domain/edgeRouting", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/domain/edgeRouting")>(),
  loadRouter: () => Promise.resolve(false),
}))

import { AgentWindowContext } from "../../agentWindow"
import { PlanGraph } from "../PlanGraph"
import type { PlanChanges } from "../PlanGraphDetails"
import { nodeFacts } from "../planGraphModel"

const plan = (id: string, fields: Partial<WorkNode> = {}): WorkNode => ({
  kind: "plan", id, title: `Title of ${id}`, state: "draft", why: null, progress: null, parent: null, after: [], actions: [], ...fields,
})
const LINKED_PLAN = plan("plan-3", {
  after: [{ id: "plan-1", reason: "needs its: schema", fulfilled: true }, { id: "plan-2", reason: null, fulfilled: false }],
  actions: ["approve", "edit_links"],
})
const NODES = [plan("plan-1", { state: "done" }), plan("plan-2"), LINKED_PLAN, plan("plan-4")]

type ChangePlan = (planId: string, changes: PlanChanges) => Promise<void>

const details = () => screen.getByRole("complementary", { name: "Details" })
const select = (id: string) => fireEvent.click(screen.getByRole("button", { name: `Card ${id}` }))

/** Shows the plan graph with `node` among the plans, and selects it. */
function renderDetails(node: WorkNode, { changePlan = vi.fn<ChangePlan>(async () => {}), graphNodes = [], others = [] }: {
  changePlan?: ChangePlan; graphNodes?: BrainstormGraphNode[]; others?: WorkNode[]
} = {}) {
  const nodes = NODES.some(({ id }) => id === node.id) ? NODES.map((other) => (other.id === node.id ? node : other)) : [...NODES, ...others, node]
  const openAgentWindow = vi.fn()
  render(
    <AgentWindowContext.Provider value={openAgentWindow}>
      <PlanGraph work={{ nodes }} graphNodes={graphNodes} shownPlanIds={new Set(nodes.map(({ id }) => id))} decisionsByNodeId={new Map()}
        renderDecisions={() => null} changePlan={changePlan} detailsOpenerOf={() => null} />
    </AgentWindowContext.Provider>,
  )
  select(node.id)
  return { changePlan, openAgentWindow }
}

const buttonNames = () => within(details()).getAllByRole("button").map((button) => button.getAttribute("aria-label") ?? button.textContent)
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
  it.each<{ actions: WorkAction[]; controls: string[] }>([
    { actions: [], controls: [] },
    { actions: ["approve"], controls: ["Approve"] },
    { actions: ["withdraw"], controls: ["Withdraw approval"] },
    { actions: ["park"], controls: ["Park"] },
    { actions: ["unpark"], controls: ["Unpark"] },
  ])("offers only the controls of $actions", ({ actions, controls }) => {
    renderDetails(plan("plan-3", { actions }))
    expect(buttonNames()).toEqual([...controls, "Close details"])
  })

  it.each<WorkState>(["draft", "stuck"])("shows the links of a %s plan without a control to edit them, also when an earlier release offers it", (state) => {
    renderDetails(plan("plan-3", { state, after: LINKED_PLAN.after, actions: ["edit_links"] }))
    expect(linkRows()).toHaveLength(2)
    expect(buttonNames()).toEqual(["Close details", expect.stringContaining("Title of plan-2"), expect.stringContaining("Title of plan-1")])
    expect(screen.queryByText("edit_links")).toBeNull()
  })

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

  it("shows an unknown state and action as text without a control", () => {
    renderDetails(plan("plan-3", { state: "paused" as WorkState, actions: ["postpone" as WorkAction] }))
    expect(screen.getByText("paused")).toBeInTheDocument()
    expect(screen.getByText("postpone")).toBeInTheDocument()
    expect(buttonNames()).toEqual(["Close details"])
  })

  it.each<{ action: WorkAction; button: string; sent: PlanChanges }>([
    { action: "park", button: "Park", sent: { parked: "yes" } },
    { action: "unpark", button: "Unpark", sent: { parked: "no" } },
  ])("sends the change of $action", async ({ action, button, sent }) => {
    const { changePlan } = renderDetails(plan("plan-3", { actions: [action] }))
    fireEvent.click(screen.getByRole("button", { name: button }))
    expect(changePlan).toHaveBeenCalledWith("plan-3", sent)
    await waitFor(() => expect(screen.getByRole("button", { name: button })).toBeEnabled())
  })

  it("starts no second change while one runs, then shows its refusal, also after a visit to another card", async () => {
    let refuse: (reason: Error) => void = () => {}
    const changePlan = vi.fn<ChangePlan>(() => new Promise((_resolve, reject) => { refuse = reject }))
    renderDetails(plan("plan-3", { actions: ["approve", "park"] }), { changePlan })
    const press = (name: string) => fireEvent.click(screen.getByRole("button", { name }))

    press("Approve")
    press("Park")
    select("plan-4")
    select("plan-3")
    press("Park")
    expect(changePlan).toHaveBeenCalledTimes(1)

    select("plan-4")
    refuse(new Error("An open question holds plan-3."))
    await waitFor(() => expect(screen.queryByRole("alert")).toBeNull())
    select("plan-3")
    expect(await screen.findByRole("alert")).toHaveTextContent("An open question holds plan-3.")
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

  it("names a plan as its card does: only the cause of a chain of stuck plans reads Blocked, and the others lead to it", async () => {
    const stuck = (id: string, awaitedId?: string) =>
      plan(id, { state: "stuck", after: awaitedId ? [{ id: awaitedId, reason: null, fulfilled: false }] : [] })
    const chain = [stuck("cause"), stuck("behind", "cause"), stuck("last", "behind")]
    const stateWords = /Blocked|Waits, then starts/
    const wordsIn = (element: Element | null | undefined) => element?.textContent?.match(stateWords)?.[0]

    const { PlanGraphSurface } = await vi.importActual<typeof import("../PlanGraphSurface")>("../PlanGraphSurface")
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
