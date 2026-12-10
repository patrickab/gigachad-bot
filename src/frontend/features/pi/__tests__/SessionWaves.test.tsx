import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import { afterEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import type { SocketObserver } from "@/features/pi/piSocket"
import type { FactoryAgentRow, FactoryAgentTable, FactoryOrchestrator, FactoryTree, FactoryTreeRow, FactoryWave, FactoryWaveList, FactoryWaveTask } from "@/lib/domain/factory"

const api = vi.hoisted(() => ({ callFactory: vi.fn() }))
const socket = vi.hoisted(() => ({ observers: new Set<SocketObserver>() }))

vi.mock("@/lib/backend/api", () => api)
vi.mock("@/components/content/LaTeXMarkdown", () => ({ LaTeXMarkdown: ({ content }: { content: string }) => <div>{content}</div> }))
vi.mock("@/features/pi/piSocket", () => ({
  observePiSocket: (observer: SocketObserver) => {
    socket.observers.add(observer)
    return () => socket.observers.delete(observer)
  },
}))

import { SessionWaves, SessionWavesPanel } from "../SessionWaves"

afterEach(() => {
  cleanup()
  api.callFactory.mockReset()
  vi.unstubAllGlobals()
})

// Every fixture is the published `waves.list` sample or an element of it, with only the fields its case is about overridden.
const SAMPLE = ANSWER_SAMPLES["waves.list"]
const [SAMPLE_WAVE] = SAMPLE.waves
const [SAMPLE_ROW] = SAMPLE.tree.now
const SAMPLE_ORCHESTRATOR_AGENT = SAMPLE.agents.rows.find((agent) => agent.type === "orchestrator")!

function task(key: string, fields: Partial<FactoryWaveTask> = {}): FactoryWaveTask {
  return { ...SAMPLE_WAVE.tasks[0], id: key, key, title: key, taskId: null, sessionId: null, state: "pending", usage: null, time: 0, context: null, ...fields }
}

function wave(id: string, fields: Partial<FactoryWave> = {}): FactoryWave {
  return { ...SAMPLE_WAVE, id, repo: "/git/repo", tag: `p/${id}`, plan: null, title: `title ${id}`, origin: "me", tasks: [], ...fields }
}

/** The sample holds no orchestrator: one of `waveId` with the launch and usage of the sample's orchestrator agent. */
function orchestrator(waveId: string, fields: Partial<FactoryOrchestrator> = {}): FactoryOrchestrator {
  const { agent, usage, context, time } = SAMPLE_ORCHESTRATOR_AGENT
  return { wave: waveId, tag: `p/${waveId}`, plan: "team/plan", agent, usage, context, time: time ?? 0, doing: null, contracts: [], tasks: [], questions: [], ...fields }
}

function row(id: string, fields: Partial<FactoryTreeRow> = {}): FactoryTreeRow {
  return {
    ...SAMPLE_ROW, id, kind: "task", mark: null, time: null, context: null, tier: null, count: null, type: null, name: id, description: "", prefix: "", step: "",
    facts: [], cost: null, status: "", open: true, detail: null, map: null, rows: [], ...fields,
  }
}

/** A tree whose `now` holds `now`; `fields` sets the other groups and the header. */
function tree(now: FactoryTreeRow[], fields: Partial<Omit<FactoryTree, "header">> & { header?: Partial<FactoryTree["header"]> } = {}): FactoryTree {
  const { header, ...groups } = fields
  const quietHeader = { ...SAMPLE.tree.header, active: 0, cost: 0 }
  return { header: { ...quietHeader, ...header }, now, plans: [], history: [], unknown: [], ...groups }
}

/** A wave row of `now` named by its tag. */
function waveRow(waveId: string): FactoryTreeRow {
  return row(`now/wave:${waveId}`, { kind: "wave", type: "wave", name: `p/${waveId}` })
}

/** A `waves.list` answer holding `waves`, one wave row each, without a brainstorm. */
function waveList(waves: FactoryWave[], fields: Partial<FactoryWaveList> = {}): FactoryWaveList {
  return { ...SAMPLE, waves, orchestrators: [], plans: [], tree: tree(waves.map((item) => waveRow(item.id))), agents: { rows: [], window: { kind: "all" }, foot: [], totals: [] }, brainstorm: null, ...fields }
}

/** The sample's coder agents, `foot` counting them unless given. */
function coderAgents(foot?: FactoryAgentTable["foot"]): FactoryAgentTable {
  const rows: FactoryAgentRow[] = SAMPLE.agents.rows.filter((agent) => agent.type === "coder")
  return { rows, window: { kind: "all" }, foot: foot ?? [{ type: "coder", count: rows.length, cost: 0, time: 0 }], totals: [] }
}

function renderPanel(onOpenTask = vi.fn()) {
  render(<SessionWavesPanel sessionId="me" onOpenTask={onOpenTask} />)
  return onOpenTask
}

describe("SessionWaves", () => {
  it("shows the waves it last read at once, before the first read answers, then the fresh ones", async () => {
    const stored = new Map<string, string>()
    vi.stubGlobal("localStorage", { getItem: (key: string) => stored.get(key) ?? null, setItem: (key: string, value: string) => { stored.set(key, value) }, removeItem: (key: string) => { stored.delete(key) } })
    let answer: (value: FactoryWaveList) => void = () => undefined
    const others = (action: string) => (action === "decisions.list" ? { decisions: [] } : { tasks: [] })
    api.callFactory.mockImplementation(async (action: string) => (action === "waves.list" ? waveList([wave("w1")]) : others(action)))
    const first = render(<SessionWavesPanel sessionId="me" onOpenTask={vi.fn()} />)
    await screen.findByText("p/w1")
    first.unmount()
    api.callFactory.mockReset()
    api.callFactory.mockImplementation((action: string) => (action === "waves.list" ? new Promise((resolve) => { answer = resolve }) : Promise.resolve(others(action))))
    renderPanel()
    expect(screen.getByText("p/w1")).toBeTruthy()
    answer(waveList([wave("w2")]))
    await screen.findByText("p/w2")
    expect(screen.queryByText("p/w1")).toBeNull()
  })
  it("renders nothing without waves", async () => {
    api.callFactory.mockResolvedValue(waveList([]))
    const { container } = render(<SessionWavesPanel sessionId="me" onOpenTask={vi.fn()} />)
    await waitFor(() => expect(api.callFactory).toHaveBeenCalled())
    expect(container.innerHTML).toBe("")
  })
  it("reports any other failed read", async () => {
    const error = vi.spyOn(console, "error").mockImplementation(() => {})
    const cause = new Error("invalid: repo must be an absolute path")
    api.callFactory.mockRejectedValue(cause)
    render(<SessionWavesPanel sessionId="me" onOpenTask={vi.fn()} />)
    await waitFor(() => expect(error).toHaveBeenCalledWith("waves.list failed", cause))
    error.mockRestore()
  })
  it("reads again on a factory change", async () => {
    let lists = 0
    api.callFactory.mockImplementation(async (action: string) => {
      if (action === "waves.list") return waveList(lists++ === 0 ? [] : [wave("w1")])
      return action === "decisions.list" ? { decisions: [] } : { tasks: [] }
    })
    renderPanel()
    await waitFor(() => expect(lists).toBe(1))
    act(() => {
      for (const observer of socket.observers) observer.onHostEvent?.({ type: "sessions_changed", sessionPaths: ["/agent/factory/waves/w1.jsonl"] })
    })
    expect(await screen.findByText("p/w1")).toBeTruthy()
  })
})

const STARTED = task("t1", { id: "task-1", taskId: "factory-t1", state: "running" })
const PENDING = task("t2", { id: "task-2" })
const WAVE = wave("w1", { repo: "/git/repo", tasks: [STARTED, PENDING] })

function panelTree(): FactoryTree {
  const waveLine = row("now/wave:w1", {
    kind: "wave", type: "wave", name: "p/w1", mark: "working", count: { done: 1, total: 2, of: "tasks" }, cost: 1.5, status: "building", time: 60_000,
    rows: [
      row("now/orchestrator:w1", { kind: "orchestrator", type: "orchestrator", name: "orchestrator", mark: "working", tier: "big", context: 12_000, cost: 0.4, status: "orchestrating", detail: { kind: "orchestrator", id: "w1" } }),
      row("now/reviewer:w1", { kind: "reviewer", type: "reviewer", name: "reviewer", cost: 0.2, status: "2 reviews", detail: { kind: "reviewer", id: "w1" } }),
      row("now/task:task-1", { kind: "task", type: "coder", name: "t1", mark: "working", cost: 0.5, status: "running", detail: { kind: "task", id: "task-1" } }),
      row("now/task:task-2", { kind: "task", type: "coder", name: "t2", mark: "waiting", facts: ["after t1"], status: "pending", detail: { kind: "task", id: "task-2" } }),
      row("now/finished:w1", { kind: "finished", name: "Finished: 1 task", open: false, rows: [row("now/task:task-0", { kind: "task", name: "t0", mark: "done" })] }),
    ],
  })
  const planLine = row("plans/plan:team/plan", {
    kind: "plan", type: "plan", name: "team/plan", description: "/git/repo", count: { done: 0, total: 1, of: "specifications" }, open: false,
    rows: [row("plans/architect:team/plan", { kind: "architect", type: "architect", name: "architect", facts: ["team/plan"], detail: { kind: "architect", id: "team/plan" } })],
  })
  return tree([waveLine], {
    plans: [planLine],
    history: [row("history/task:old", { name: "old task", mark: "done" })],
    header: { cost: 12.34, active: 2, perTask: { window: { kind: "plans", n: 2 }, plans: 2, tasks: 8, cost: 3.08, allInCost: null, time: 15 * 60_000, throughput: null } },
  })
}

function renderTree(onOpenTask = vi.fn()) {
  render(<SessionWaves tree={panelTree()} waves={[WAVE]} orchestrators={[orchestrator("w1", { contracts: [{ name: "api/shape", op: null }] })]} onOpenTask={onOpenTask} />)
  return onOpenTask
}

/** The tree's lines of every shown group in order, each with its text and kind. */
function treeLines() {
  return Array.from(screen.getByRole("region", { name: "Waves" }).querySelectorAll<HTMLElement>("li[data-kind]"))
}

function lineOf(name: string): HTMLElement {
  return treeLines().find((item) => within(item).queryByText(name, { selector: "[data-cell=name]" }))!
}

describe("SessionWaves above the composer", () => {
  it("caps its height at 40vh while undragged and scrolls inside", () => {
    render(<SessionWaves tree={tree([waveRow("w1")])} waves={[wave("w1")]} onOpenTask={vi.fn()} />)
    const cls = screen.getByRole("region", { name: "Waves" }).className
    expect(cls).toContain("max-h-[40vh]")
    expect(cls).toContain("overflow-y-auto")
  })

  const decision = (answers: string, title = "answered the coder") => ({ at: "t", answers, card: { v: 1 as const, kind: "decision" as const, tone: "quiet" as const, title, answers } })

  it("shows with decisions but no waves, its Decisions entry jumping through the transcript", () => {
    const cards = { notices: new Set(["k1"]), revealNotice: vi.fn() }
    render(<SessionWaves tree={null} waves={[]} decisions={[decision("k1"), decision("gone", "answered another")]} cards={cards} onOpenTask={vi.fn()} />)
    const header = screen.getByRole("button", { name: /^Factory/ })
    expect(header.textContent).not.toContain("needs you")
    fireEvent.click(header)
    fireEvent.click(screen.getByRole("button", { name: /Decisions · 2/ }))
    fireEvent.click(screen.getByRole("button", { name: "answered the coder" }))
    expect(cards.revealNotice).toHaveBeenCalledWith("k1")
    // Its card is not in this transcript: no jump offered
    expect(screen.queryByRole("button", { name: "answered another" })).toBeNull()
    expect(screen.getByText("answered another")).toBeTruthy()
  })

  it("rendered <SessionWaves> with tree rows and the sample's two coder agents", () => {
    render(<SessionWaves tree={tree([waveRow("w1")])} waves={[wave("w1")]} agents={coderAgents()} onOpenTask={vi.fn()} />)
    const summary = screen.getByRole("button", { name: /Agents · 2/ })
    expect(screen.queryByRole("table", { name: "Agents" })).toBeNull()
    expect(summary.compareDocumentPosition(screen.getByText("p/w1")) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    fireEvent.click(summary)
    expect(within(screen.getByRole("table", { name: "Agents" })).getAllByText("coder")).toHaveLength(2)
  })

  it("counts the agents by the foot, not by the rows window", () => {
    const agents = coderAgents([{ type: "coder", count: 729, cost: 0, time: 0 }, { type: "scout", count: 741, cost: 0, time: 0 }])
    render(<SessionWaves tree={tree([waveRow("w1")])} waves={[wave("w1")]} agents={agents} onOpenTask={vi.fn()} />)
    expect(screen.getByRole("button", { name: /Agents · 1470/ })).toBeTruthy()
  })

  it("lists the decisions from decisions.list", async () => {
    api.callFactory.mockImplementation(async (action: string, params: unknown) => {
      if (action === "decisions.list") {
        expect(params).toEqual({ origin: "me" })
        return { decisions: [decision("k1")] }
      }
      return action === "waves.list" ? waveList([wave("w1")]) : { tasks: [] }
    })
    renderPanel()
    fireEvent.click(await screen.findByRole("button", { name: /Decisions/ }))
    expect(screen.getByText("answered the coder")).toBeTruthy()
  })

  it("drops a decisions.list entry without a card", async () => {
    api.callFactory.mockImplementation(async (action: string) => {
      if (action === "decisions.list") return { decisions: [{ at: "t", answers: "k0" }, decision("k1")] }
      return action === "waves.list" ? waveList([wave("w1")]) : { tasks: [] }
    })
    renderPanel()
    fireEvent.click(await screen.findByRole("button", { name: /Decisions · 1/ }))
    expect(screen.getByText("answered the coder")).toBeTruthy()
  })
})

describe("SessionWaves rendered with a tree, waves and orchestrators", () => {
  it("renders the published waves.list sample as the factory answers it", async () => {
    api.callFactory.mockImplementation(async (action: string) => {
      if (action === "waves.list") return SAMPLE
      return action === "decisions.list" ? { decisions: [] } : { tasks: [] }
    })
    renderPanel()
    const header = await screen.findByRole("button", { expanded: true, name: /Factory/ })
    for (const text of ["$9.00", "3 active"]) expect(header.textContent).toContain(text)
    expect(treeLines().map((item) => item.dataset.kind)).toEqual(["wave", "orchestrator", "reviewer", "task", "task", "scout", "finished", "brainstorm", "plan"])
    expect(within(lineOf("orchestrator")).getByText("big")).toBeTruthy()
    expect(screen.getByRole("button", { name: /Agents · 6/ })).toBeTruthy()
  })

  it("renders the sample with every cost and time unknown as the unknown mark, never as 0", async () => {
    const unknownPerTask = { ...SAMPLE.tree.header.perTask, cost: null, allInCost: null, time: null, throughput: null }
    const unknownTotals = (totals: FactoryAgentTable["foot"]) => totals.map((total) => ({ ...total, cost: null, time: null }))
    const unknownCosts: FactoryWaveList = {
      ...SAMPLE,
      tree: { ...SAMPLE.tree, header: { ...SAMPLE.tree.header, cost: null, perTask: unknownPerTask } },
      agents: {
        ...SAMPLE.agents,
        rows: SAMPLE.agents.rows.map((agent) => ({ ...agent, usage: null, time: null })),
        foot: unknownTotals(SAMPLE.agents.foot),
        totals: unknownTotals(SAMPLE.agents.totals),
      },
    }
    api.callFactory.mockImplementation(async (action: string) => {
      if (action === "waves.list") return unknownCosts
      return action === "decisions.list" ? { decisions: [] } : { tasks: [] }
    })
    renderPanel()
    const header = await screen.findByRole("button", { expanded: true, name: /Factory/ })
    expect(header.textContent).toContain("?")
    fireEvent.click(screen.getByRole("button", { name: /Agents · 6/ }))
    const agentsTable = screen.getByRole("table", { name: "Agents" })
    expect(within(agentsTable).getAllByText("?").length).toBeGreaterThan(0)
    expect(agentsTable.textContent).not.toMatch(/\$0\.0/)
  })

  it("shows the totals on the header, the rows in tree order, cost then status last", () => {
    renderTree()
    const header = screen.getByRole("button", { expanded: true, name: /Factory/ })
    for (const text of ["Factory", "$12.34", "2 active", "last 2 plans · $3.08/task · 15m00s/task"]) expect(header.textContent).toContain(text)
    const kinds = treeLines().map((item) => item.dataset.kind)
    expect(kinds).toEqual(["wave", "orchestrator", "reviewer", "task", "task", "finished", "plan"])
    expect(kinds.filter((kind) => kind === "orchestrator")).toHaveLength(1)
    const lines = [header, ...treeLines().map((item) => item.firstElementChild as HTMLElement)]
    const waveCells = Array.from(lineOf("p/w1").firstElementChild!.children)
    expect(waveCells.slice(-2).map((cell) => cell.textContent)).toEqual(["$1.50", "building"])
    for (const line of lines) expect((line.lastElementChild as HTMLElement).style.width).toBe(`${"orchestrating".length}ch`)
  })
})

describe("clicks on lines of SessionWaves", () => {
  it("toggles rows, opens a started task and floats the details", async () => {
    api.callFactory.mockImplementation(async (action: string) => {
      if (action === "waves.get") return { wave: { ...WAVE, taskReviews: [], contracts: [] } }
      const plan = ANSWER_SAMPLES["plans.get"]
      return { ...plan, plan: "team/plan", specifications: [{ ...plan.specifications[0], id: "specification-2", title: "second" }] }
    })
    const onOpenTask = renderTree()
    fireEvent.click(within(lineOf("team/plan")).getByRole("button"))
    fireEvent.click(within(lineOf("Finished: 1 task")).getByRole("button"))
    expect(within(lineOf("Finished: 1 task")).getByRole("button").getAttribute("aria-expanded")).toBe("true")
    fireEvent.click(within(lineOf("t1")).getByRole("button"))
    expect(onOpenTask).toHaveBeenCalledWith("/git/repo", "factory-t1")
    fireEvent.click(within(lineOf("orchestrator")).getByRole("button"))
    expect(await screen.findByText(/api\/shape/)).toBeTruthy()
    fireEvent.keyDown(document, { key: "Escape" })
    fireEvent.click(within(lineOf("reviewer")).getByRole("button"))
    await waitFor(() => expect(api.callFactory).toHaveBeenCalledWith("waves.get", { id: "w1" }))
    fireEvent.keyDown(document, { key: "Escape" })
    fireEvent.click(within(lineOf("architect")).getByRole("button"))
    await waitFor(() => expect(api.callFactory).toHaveBeenCalledWith("plans.get", { plan: "team/plan" }))
    expect(await screen.findByText(/## specification-2: second/)).toBeTruthy()
    fireEvent.keyDown(document, { key: "Escape" })
    const waveButton = within(lineOf("p/w1")).getByRole("button")
    fireEvent.click(waveButton)
    expect(waveButton.getAttribute("aria-expanded")).toBe("false")
    expect(screen.queryByText("t1")).toBeNull()
  })
})

describe("SessionWaves sections", () => {
  const sectionLines = () => screen.getAllByText(/^(Now|Plans|History) · /).map((line) => line.textContent)

  it("draws Now, Plans and History in order with counts, History closed until toggled", () => {
    renderTree()
    expect(sectionLines()).toEqual(["Now · 1", "Plans · 1", "History · 1"])
    expect(screen.getByRole("list", { name: "Now" })).toBeTruthy()
    expect(screen.getByRole("list", { name: "Plans" })).toBeTruthy()
    expect(screen.queryByText("old task")).toBeNull()
    const history = screen.getByRole("button", { name: "History · 1" })
    expect(history.getAttribute("aria-expanded")).toBe("false")
    fireEvent.click(history)
    expect(screen.getByText("old task")).toBeTruthy()
    fireEvent.click(screen.getByRole("button", { name: "Now · 1" }))
    expect(screen.queryByRole("list", { name: "Now" })).toBeNull()
  })

  it("reads idle for an empty Now and leaves out empty Plans and History", () => {
    render(<SessionWaves tree={tree([], { history: [row("history/task:old", { name: "old task" })] })} waves={[]} onOpenTask={vi.fn()} />)
    fireEvent.click(screen.getByRole("button", { name: /^Factory/ }))
    expect(sectionLines()).toEqual(["Now · idle", "History · 1"])
  })

  it("is absent while all groups and the decisions are empty", () => {
    const { container } = render(<SessionWaves tree={tree([])} waves={[wave("w1")]} decisions={[]} onOpenTask={vi.fn()} />)
    expect(container.innerHTML).toBe("")
  })

  it("draws a title's prefix in its own column before the text", () => {
    render(<SessionWaves tree={tree([row("now/wave:w1", { kind: "wave", name: "repo", prefix: "feat(ui)", description: "grouped tree" }), row("now/wave:w2", { kind: "wave", name: "repo2", description: "untitled" })])} waves={[wave("w1")]} onOpenTask={vi.fn()} />)
    const prefixCell = screen.getByText("feat(ui)")
    expect(prefixCell.style.width).toBe(`${"feat(ui)".length}ch`)
    expect(prefixCell.nextElementSibling?.textContent).toBe("grouped tree")
  })
})

describe("SessionWaves name cells", () => {
  it("gives every name cell the 90th percentile width and the long name whole", () => {
    const long = "x".repeat(60)
    const rows = [...Array.from({ length: 10 }, (_, index) => row(`r${index}`, { name: `n${index}` })), row("long", { name: long })]
    render(<SessionWaves tree={tree(rows)} waves={[wave("w1")]} onOpenTask={vi.fn()} />)
    const nameLengths = ["Factory", ...rows.map((item) => item.name)].map((name) => name.length).sort((a, b) => a - b)
    const expected = nameLengths[Math.ceil(0.9 * nameLengths.length) - 1]
    const cells = Array.from(document.querySelectorAll<HTMLElement>("[data-cell=name]"))
    expect(cells).toHaveLength(12)
    for (const cell of cells) expect(cell.style.width).toBe(`${expected}ch`)
    expect(cells.some((cell) => cell.textContent === long)).toBe(true)
  })
})
