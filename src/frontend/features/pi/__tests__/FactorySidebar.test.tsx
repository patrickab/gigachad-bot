import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import type { Brainstorm, BrainstormRef, GraphNode, GraphStatus } from "@/lib/domain/brainstorm"

const api = vi.hoisted(() => {
  class ApiError extends Error {
    constructor(message: string, readonly status: number, readonly code?: string) { super(message) }
  }
  return { callFactory: vi.fn(), loadFileViewerText: vi.fn(), writeRootFile: vi.fn(), ApiError }
})

vi.mock("@/lib/backend/api", () => api)
vi.mock("@/features/pi/piSocket", () => ({ observePiSocket: () => () => {} }))
vi.mock("@/contexts/SettingsContext", () => ({ useNeovimSetting: () => ({ available: false, enabled: false, setPreferred: () => {} }) }))

import { TabContext, type TabContextValue } from "@/contexts/TabContext"
import { useTabWorkingDirectory } from "@/contexts/tabWorkingDirectory"
import { FilePanelProvider, FilePanelSlot, useOpenFile } from "@/features/editor/FilePanel"
import { BtwTab } from "../BtwPanel"
import type { BtwThread } from "../btw"
import { FactoryBrainstorm, FactorySidebar } from "../FactorySidebar"

const REF: BrainstormRef = { repo: "/git/repo", store: "repo/brainstorm" }
const node = (kind: GraphNode["kind"], id: string, title: string, state: string, from: string[] = []): GraphNode =>
  ({ kind, id, title, state, cost: 0, tokens: { input: 0, output: 0 }, status: "decided", needsOwner: false, from, missing: [] })
const record = (kind: GraphNode["kind"], id: string, title: string, status: GraphStatus, from: string[] = []): GraphNode =>
  ({ ...node(kind, id, title, "", from), state: null, status })
const NODES = [
  record("idea", "i1", "An idea", "open"),
  record("idea", "i2", "Other idea", "planned"),
  record("question", "q1", "Shared question", "open", ["i1", "i2"]),
  record("plan", "p1", "Landed plan", "landed"),
  node("wave", "w1", "m1/w1: Wave", "merged", ["p1"]),
  node("task", "t1", "Task one", "done", ["w1"]),
]
const BRAINSTORM: Brainstorm = {
  repo: REF.repo, store: REF.store,
  logs: {
    idea: { seq: 0, items: [] }, question: { seq: 0, items: [] }, decision: { seq: 0, items: [] },
    plan: { seq: 0, items: [] }, specification: { seq: 0, items: [] },
    point: { seq: 0, items: [] }, feedback: { seq: 0, items: [] },
  },
  graph: { nodes: NODES, roots: ["i1", "i2", "p1"] },
}

beforeEach(() => {
  api.callFactory.mockImplementation(async (action: string) => {
    if (action === "brainstorm.get") return BRAINSTORM
    throw new api.ApiError("unknown", 404, "not_found")
  })
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

/** The row of the card titled `title` (its summary button), and the action buttons beside it. */
function cardRow(title: string, index = 0): HTMLElement {
  const row = screen.getAllByText(title)[index].closest(".group\\/row")
  if (!(row instanceof HTMLElement)) throw new Error(`No card row for ${title}`)
  return row
}

describe("FactoryBrainstorm", () => {
  it("renders the graph as cards, filters open ones and opens tasks and contexts", async () => {
    const onOpenTask = vi.fn()
    const onOpenContext = vi.fn()
    render(<FactoryBrainstorm brainstormRef={REF} onOpenTask={onOpenTask} onOpenContext={onOpenContext} />)

    expect(await screen.findAllByText("An idea")).not.toHaveLength(0)
    expect(screen.getAllByText("Shared question")).toHaveLength(2)

    fireEvent.click(screen.getByText("Landed plan"))
    fireEvent.click(screen.getByText("m1/w1: Wave"))
    fireEvent.click(within(cardRow("Task one")).getByRole("button", { name: "Open" }))
    expect(onOpenTask).toHaveBeenCalledWith("/git/repo", "t1")
    fireEvent.click(within(cardRow("Task one")).getByRole("button", { name: "Coder context" }))
    expect(onOpenContext).toHaveBeenCalledWith({ kind: "agent", handle: "coder:t1" })
    fireEvent.click(within(cardRow("m1/w1: Wave")).getByRole("button", { name: "Orchestrator context" }))
    expect(onOpenContext).toHaveBeenCalledWith({ kind: "agent", handle: "orchestrator:w1" })
    fireEvent.click(screen.getByRole("button", { name: "Docs" }))
    expect(onOpenContext).toHaveBeenCalledWith({ kind: "docs", repo: "/git/repo" })

    fireEvent.click(screen.getByRole("button", { name: "Only open" }))
    expect(screen.getByRole("button", { name: "Only open" })).toHaveAttribute("aria-pressed", "true")
    expect(screen.queryByText("Landed plan")).not.toBeInTheDocument()
    expect(screen.getAllByText("Shared question")).toHaveLength(2)
  })
})

describe("FactoryBrainstorm status, needs-you and the factory chain", () => {
  const withStatus = (base: GraphNode, extra: Partial<GraphNode>): GraphNode => ({ ...base, ...extra })
  const architect = withStatus(node("agent", "architect:repo/p1", "Plan the work", "done", ["p1"]), {
    cost: 0.12, tokens: { input: 1200, output: 34 }, status: "building",
    agent: { role: "architect", tier: "small", model: "anthropic/claude-sonnet", thinking: null, cacheShare: 0.15, handle: "architect:repo/p1" },
  })
  const nodes = [
    withStatus(record("idea", "i1", "Open idea", "open"), { needsOwnerCount: 1 }),
    withStatus(record("question", "q1", "Which way?", "open", ["i1"]), { needsOwner: true }),
    withStatus(record("plan", "p1", "Building plan", "building"), { needsOwnerCount: 0 }),
    withStatus(node("wave", "w1", "m1/w1: Wave", "building", ["p1"]), { status: "building" }),
    withStatus(node("task", "t1", "Task one", "running", ["w1"]), { status: "building" }),
    architect,
    withStatus(record("idea", "i2", "Landed idea", "landed"), { needsOwnerCount: 0 }),
    withStatus(record("idea", "i3", "Parked idea", "parked"), { needsOwnerCount: 0 }),
  ]
  const brainstorm: Brainstorm = { ...BRAINSTORM, graph: { nodes, roots: ["i1", "p1", "i2", "i3"] } }
  const currentStep = (title: string) =>
    within(within(screen.getByRole("group", { name: title })).getByRole("list", { name: "Pipeline" })).getByRole("listitem", { current: "step" })

  beforeEach(() => {
    api.callFactory.mockImplementation(async () => brainstorm)
  })

  it("shows each root's pipeline step and the needs-you markers, and filters roots by status", async () => {
    render(<FactoryBrainstorm brainstormRef={REF} onOpenTask={vi.fn()} onOpenContext={vi.fn()} />)
    await screen.findByText("Open idea")

    expect(currentStep("Building plan")).toHaveTextContent("building")
    expect(currentStep("Parked idea")).toHaveTextContent("parked")
    expect(within(screen.getByRole("group", { name: "Open idea" })).getByRole("img", { name: "1 needs you" })).toBeInTheDocument()
    expect(within(screen.getByRole("group", { name: "Which way?" })).getByRole("img", { name: "needs you" })).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "landed 1" }))
    expect(screen.getByText("Landed idea")).toBeInTheDocument()
    expect(screen.queryByText("Open idea")).not.toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "open 1" })).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "landed 1" }))
    expect(screen.getByText("Open idea")).toBeInTheDocument()
  })

  it("nests agent cards under their plan with role, launch and spend, opens their context and keeps waves closed", async () => {
    const onOpenContext = vi.fn()
    render(<FactoryBrainstorm brainstormRef={REF} onOpenTask={vi.fn()} onOpenContext={onOpenContext} />)
    const agentCard = await screen.findByRole("group", { name: "Plan the work" })

    expect(agentCard).toHaveTextContent("architect")
    expect(agentCard).toHaveTextContent("small · claude-sonnet")
    expect(agentCard).toHaveTextContent("15% cache")
    expect(within(agentCard).getByLabelText("Tokens and cost")).toHaveTextContent("↑1.2k ↓34 · $0.12")
    fireEvent.click(within(agentCard).getByRole("button", { name: /Plan the work/ }))
    expect(onOpenContext).toHaveBeenCalledWith({ kind: "agent", handle: "architect:repo/p1" })

    expect(screen.getByText("m1/w1: Wave")).toBeInTheDocument()
    expect(screen.queryByText("Task one")).not.toBeInTheDocument()
  })
})

describe("FactoryBrainstorm plan notes and unknown kinds", () => {
  const meta = (id: string) => ({ id, seq: 1, at: "2026-01-01T00:00:00Z", by: "factory" })
  const point = (id: string, state: "open" | "closed", text: string) => ({
    ...meta(id), key: id, kind: "risk" as const, state, text, file: "", line: 0, waveId: "", wave: "", task: "", why: "", from: ["p1"],
  })
  const brainstorm: Brainstorm = {
    ...BRAINSTORM,
    logs: {
      ...BRAINSTORM.logs,
      point: { seq: 2, items: [point("pt1", "open", "Races on restart"), point("pt2", "closed", "Old risk")] },
      feedback: { seq: 1, items: [{ ...meta("fb1"), kind: "context", what: "Read too much", cost: "", suggestion: "", task: "", wave: "", from: ["p1"] }] },
    },
    graph: {
      nodes: [
        record("plan", "p1", "Noted plan", "planned"),
        record("point", "pt1", "risk: Races on restart", "open", ["p1"]),
        record("point", "pt2", "risk: Old risk", "landed", ["p1"]),
        record("feedback", "fb1", "context: Read too much", "open", ["p1"]),
        node("future" as GraphNode["kind"], "x1", "From a newer factory", "open"),
      ],
      roots: ["p1", "x1"],
    },
  }

  beforeEach(() => {
    api.callFactory.mockImplementation(async () => brainstorm)
  })

  it("folds a plan's points and feedback into one count line and renders an unknown kind", async () => {
    render(<FactoryBrainstorm brainstormRef={REF} onOpenTask={vi.fn()} onOpenContext={vi.fn()} />)
    const plan = await screen.findByRole("group", { name: "Noted plan" })
    expect(screen.getByRole("group", { name: "From a newer factory" })).toBeInTheDocument()
    expect(screen.queryByRole("group", { name: "risk: Races on restart" })).not.toBeInTheDocument()

    fireEvent.click(within(plan).getByText("2 points (1 open) · 1 feedback"))
    expect(within(plan).getByText("risk: Races on restart")).toBeInTheDocument()
    expect(within(plan).getByText("context: Read too much")).toBeInTheDocument()
  })
})

describe("FactoryBrainstorm with an answer shaped like the core's", () => {
  const meta = (id: string, by = "user") => ({ id, seq: 1, at: "2026-01-01T00:00:00Z", by })
  const idea = (id: string, title: string) => ({ ...meta(id), title, text: `${title}, in detail`, priority: 0, parked: "no" as const, from: [] })
  const question = (id: string, from: string) => ({ ...meta(id), title: `Q ${id}`, text: "", state: "answered", from: [from] })
  const decision = (id: string, from: string[], by = "user") => ({ ...meta(id, by), title: `D ${id}`, text: "Because", priority: 0, from })
  const plan = (id: string, name: string, from: string[]) => ({
    ...meta(id), plan_name: name, approved: "yes" as const, architect: "no" as const, factory_plans: [`repo/${name}`], priority: 0, from,
  })
  const specification = (id: string, planName: string, from: string[]) => ({
    ...meta(id), plan_name: planName, title: `S ${id}`, repo: "", today: ["Today"], requirements: ["Must"], constraints: [],
    priority: 0, from,
  })
  const agent = (id: string, role: string, status: GraphStatus, from: string[]): GraphNode => ({
    ...node("agent", id, `${role} ${id}`, "done", from), status,
    agent: { role, tier: "small", model: "anthropic/claude", thinking: "high", cacheShare: 0.5, handle: `${role}:${id}` },
  })
  const work = (kind: "wave" | "task", id: string, state: string, status: GraphStatus, from: string[]): GraphNode =>
    ({ ...node(kind, id, `${kind} ${id}`, state, from), status })
  const brainstorm: Brainstorm = {
    repo: REF.repo, store: REF.store,
    logs: {
      idea: { seq: 3, items: [idea("idea-1", "Landed idea"), idea("idea-2", "Building idea"), { ...idea("idea-3", "Parked idea"), parked: "yes" }] },
      question: { seq: 2, items: [question("q1", "idea-1"), question("q2", "idea-2")] },
      decision: { seq: 3, items: [decision("d1", ["q1"]), decision("d2", ["q2"]), decision("d3", ["plan-2"], "orchestrator")] },
      plan: { seq: 2, items: [plan("plan-1", "landed-plan", ["s1"]), plan("plan-2", "running-plan", ["s2"])] },
      specification: { seq: 2, items: [specification("s1", "landed-plan", ["d1"]), specification("s2", "running-plan", ["d2"])] },
      point: {
        seq: 1,
        items: [{ ...meta("pt1", "reviewer"), key: "k", kind: "risk", state: "open", text: "Risk", file: "", line: 0, waveId: "w2", wave: "", task: "", why: "", from: ["plan-2"] }],
      },
      feedback: { seq: 1, items: [{ ...meta("fb1", "coder"), kind: "context", what: "Read much", cost: "", suggestion: "", task: "", wave: "", from: ["plan-2"] }] },
    },
    graph: {
      nodes: [
        { ...record("idea", "idea-1", "Landed idea", "landed"), needsOwnerCount: 0 },
        { ...record("idea", "idea-2", "Building idea", "building"), needsOwnerCount: 0 },
        { ...record("idea", "idea-3", "Parked idea", "parked"), needsOwnerCount: 0 },
        record("question", "q1", "Q q1", "answered", ["idea-1"]),
        record("question", "q2", "Q q2", "answered", ["idea-2"]),
        record("decision", "d1", "D d1", "landed", ["q1"]),
        record("decision", "d2", "D d2", "building", ["q2"]),
        record("specification", "s1", "S s1", "landed", ["d1"]),
        record("specification", "s2", "S s2", "building", ["d2"]),
        record("plan", "plan-1", "landed-plan", "landed", ["s1"]),
        record("plan", "plan-2", "running-plan", "building", ["s2"]),
        record("decision", "d3", "D d3", "decided", ["plan-2"]),
        record("point", "pt1", "risk: Risk", "decided", ["plan-2"]),
        record("feedback", "fb1", "context: Read much", "decided", ["plan-2"]),
        work("wave", "w1", "merged", "landed", ["plan-1"]),
        work("task", "t1", "done", "landed", ["w1"]),
        agent("a1", "coder", "landed", ["t1"]),
        work("wave", "w2", "building", "building", ["plan-2"]),
        work("task", "t2", "running", "building", ["w2"]),
        { ...agent("a2", "coder", "building", ["t2"]), state: "running" },
      ],
      roots: ["idea-1", "idea-2", "idea-3"],
    },
  }

  beforeEach(() => {
    api.callFactory.mockImplementation(async () => brainstorm)
  })

  it("renders the ideas' cards with Only open off and keeps the unfinished ones with it on", async () => {
    render(<FactoryBrainstorm brainstormRef={REF} onOpenTask={vi.fn()} onOpenContext={vi.fn()} />)
    for (const title of ["Landed idea", "Building idea", "Parked idea"]) {
      expect(await screen.findByRole("group", { name: title })).toBeInTheDocument()
    }

    fireEvent.click(screen.getByRole("button", { name: "Only open" }))
    expect(screen.getByRole("group", { name: "Building idea" })).toBeInTheDocument()
    expect(screen.getByRole("group", { name: "Parked idea" })).toBeInTheDocument()
    expect(screen.queryByRole("group", { name: "Landed idea" })).not.toBeInTheDocument()
  })

  it("says it is loading, then why the brainstorm could not be read, instead of showing an empty tab", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {})
    let failRead: (cause: Error) => void = () => {}
    api.callFactory.mockImplementation(() => new Promise((_, reject) => { failRead = reject }))
    render(<FactoryBrainstorm brainstormRef={REF} onOpenTask={vi.fn()} onOpenContext={vi.fn()} />)
    expect(screen.getByText("Loading the brainstorm…")).toBeInTheDocument()

    await act(async () => failRead(new api.ApiError("undefined is not an object", 500, "failed")))
    expect(screen.getByRole("alert")).toHaveTextContent("The brainstorm could not be read: undefined is not an object")
    expect(screen.queryByText("Loading the brainstorm…")).not.toBeInTheDocument()
  })
})

function WorkingDirectory({ directory }: { directory: string }) {
  useTabWorkingDirectory(directory)
  return null
}

function OpenFileButton({ path }: { path: string }) {
  const openFile = useOpenFile()
  return <button onClick={() => openFile(path)}>open file</button>
}

describe("FactorySidebar in the file panel", () => {
  it("shares one panel with btw and an open file: tabs in order, the file named relative to the working directory", async () => {
    vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} })
    const tab = { tab: { id: "tab-1" } } as TabContextValue
    const btwThread: BtwThread = { id: "btw-1", question: "why?", answer: "", status: "streaming", followUps: [], createdAt: "2026-01-01T00:00:00Z" }
    const btwActions = { followUp: vi.fn(), cancel: vi.fn(), dismiss: vi.fn() }
    render(
      <TabContext.Provider value={tab}>
        <FilePanelProvider>
          <WorkingDirectory directory="/git/repo" />
          <FactorySidebar brainstormRef={REF} onOpenTask={vi.fn()} onOpenContext={vi.fn()} />
          <BtwTab threads={[btwThread]} actions={btwActions} />
          <OpenFileButton path="/git/repo/docs/plot.png" />
          <FilePanelSlot />
        </FilePanelProvider>
      </TabContext.Provider>,
    )
    const tabNames = () => screen.getAllByRole("tab").map((tabButton) => tabButton.textContent)
    expect(tabNames()).toEqual(["Brainstorm", "btw"])
    expect(screen.getByRole("tab", { name: "btw" })).toHaveAttribute("aria-selected", "true")

    fireEvent.click(screen.getByRole("button", { name: "open file" }))
    expect(await screen.findByRole("tab", { name: "docs/plot.png" })).toBeInTheDocument()
    expect(screen.getAllByRole("complementary", { name: "File panel" })).toHaveLength(1)
    expect(tabNames()).toEqual(["Brainstorm", "btw", "docs/plot.png"])
    expect(screen.getByRole("tab", { name: "docs/plot.png" })).toHaveAttribute("aria-selected", "true")

    fireEvent.click(screen.getByRole("tab", { name: "Brainstorm" }))
    expect(screen.getByRole("tab", { name: "Brainstorm" })).toHaveAttribute("aria-selected", "true")
    expect(await screen.findAllByText("An idea")).not.toHaveLength(0)

    fireEvent.click(screen.getByRole("button", { name: "Close btw" }))
    expect(btwActions.dismiss).toHaveBeenCalledWith("btw-1")
  })
})
