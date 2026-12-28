// Tests of a plan's tree as drawn: rows and their figures, the timeline view, collapsing, and opening an agent's page.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import type { ReactNode } from "react"

vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  updateUserSettings: vi.fn(async () => ({})),
}))
import { AgentWindowContext } from "../agentWindow"
import { PlanTree, SlimTreeContext } from "../PlanTree"
import type { PlanTree as PlanTreeModel, PlanTreeAgent, PlanTreeBranch, PlanTreeSummary, PlanTreeTask } from "../planTree"

// Every tree is built by hand in the contract's shape (plan-tree-model); the plan's axis runs from START_MS to NOW_MS.
const START_MS = Date.UTC(2025, 0, 1, 12)
const NOW_MS = START_MS + 100_000

beforeEach(() => {
  const stored = new Map<string, string>()
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => stored.get(key) ?? null,
    setItem: (key: string, value: string) => { stored.set(key, value) },
  })
  vi.useFakeTimers({ toFake: ["Date"] })
  vi.setSystemTime(NOW_MS)
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

function agent(handle: string, fields: Partial<PlanTreeAgent> = {}): PlanTreeAgent {
  return { handle, role: "coder", tier: "big", name: handle, status: "done", span: null, tokens: null, cost: null, ...fields }
}

function summary(fields: Partial<PlanTreeSummary> = {}): PlanTreeSummary {
  return { span: null, tasksDone: 0, tasksTotal: 0, openPoints: 0, tokens: null, cost: null, ...fields }
}

function task(id: string, agents: PlanTreeAgent[]): PlanTreeTask {
  return { id, title: `task ${id}`, status: "running", commit: null, agents }
}

function branch(id: string, fields: Partial<PlanTreeBranch> = {}): PlanTreeBranch {
  return { id, kind: "specification", title: `spec ${id}`, specification: null, status: "running", summary: summary(), agents: [], tasks: [], ...fields }
}

function plan(fields: Partial<PlanTreeModel> = {}): PlanTreeModel {
  return { status: "running", summary: summary({ span: { startedMs: START_MS, endedMs: null } }), agents: [], branches: [], landing: null, ...fields }
}

function renderTree(tree: PlanTreeModel, openAgentWindow: ((handle: string) => void) | null = vi.fn(), belowPlanRow?: ReactNode) {
  return render(
    <AgentWindowContext.Provider value={openAgentWindow}>
      <PlanTree tree={tree} planTitle="The plan" belowPlanRow={belowPlanRow} />
    </AgentWindowContext.Provider>,
  )
}

/** The row of the agent `handle`. */
function agentRow(handle: string): HTMLElement {
  const row = document.querySelector<HTMLElement>(`[data-agent="${handle}"]`)
  if (!row) throw new Error(`no row of ${handle}`)
  return row
}

/** The bar of the agent row of `handle`. */
function barOf(handle: string): HTMLElement {
  const bar = agentRow(handle).querySelector<HTMLElement>("[data-bar]")
  if (!bar) throw new Error(`no bar on the row of ${handle}`)
  return bar
}

describe("PlanTree", () => {
  it("shows figures without bars by default; the switch shows bars without figures on every card and is remembered", () => {
    const ended = agent("ended", { span: { startedMs: START_MS + 20_000, endedMs: START_MS + 50_000 } })
    const tree = plan({ branches: [branch("s1", { tasks: [task("t1", [ended])] })] })
    const { container } = render(<><PlanTree tree={tree} planTitle="one" /><PlanTree tree={tree} planTitle="two" /></>)
    expect(container.querySelector("[data-bar]")).toBeNull()
    expect(container.querySelectorAll("[data-cell='figures']").length).toBeGreaterThan(0)

    fireEvent.click(screen.getAllByRole("button", { name: "Show timeline" })[0])
    expect(container.querySelectorAll("[data-bar]")).toHaveLength(2)
    expect(container.querySelector("[data-cell='figures']")).toBeNull()
    expect(JSON.parse(localStorage.getItem("user-settings") ?? "{}").plan_tree_view).toBe("timeline")
  })

  it("shows neither figures nor the timeline switch where it is slim", () => {
    const tree = plan({ branches: [branch("s1", { tasks: [task("t1", [agent("coder")])] })] })
    const { container } = render(<SlimTreeContext.Provider value><PlanTree tree={tree} planTitle="one" /></SlimTreeContext.Provider>)
    expect(agentRow("coder")).toBeTruthy()
    expect(container.querySelector("[data-cell='figures']")).toBeNull()
    expect(screen.queryByRole("button", { name: "Show timeline" })).toBeNull()
  })

  it("brings the focused row into sight once its branch arrives, and not again with later answers", () => {
    const broughtIntoSight: (string | undefined)[] = []
    Element.prototype.scrollIntoView = function (this: HTMLElement) { broughtIntoSight.push(this.dataset.part) }
    const focused = (branches: PlanTreeBranch[]) => <PlanTree tree={plan({ branches })} planTitle="one" focusId="s1" />
    const { rerender } = render(focused([]))
    expect(broughtIntoSight).toEqual([])
    rerender(focused([branch("s1")]))
    rerender(focused([branch("s1"), branch("s2")]))
    expect(broughtIntoSight).toEqual(["s1"])
  })

  it("places bars by their span on the plan's axis, a running bar reaching now with a live end", () => {
    localStorage.setItem("user-settings", JSON.stringify({ plan_tree_view: "timeline" }))
    const ended = agent("ended", { span: { startedMs: START_MS + 20_000, endedMs: START_MS + 50_000 } })
    const running = agent("running", { status: "running", span: { startedMs: START_MS + 60_000, endedMs: null } })
    renderTree(plan({ branches: [branch("s1", { tasks: [task("t1", [ended, running])] })] }))

    expect(barOf("ended").style).toMatchObject({ left: "20%", width: "30%" })
    expect(barOf("running").style).toMatchObject({ left: "60%", width: "40%" })
    expect(barOf("ended").querySelector("[aria-label='Live']")).toBeNull()
    expect(barOf("running").querySelector("[aria-label='Live']")).not.toBeNull()
  })

  it("draws the now line only while the plan runs", () => {
    localStorage.setItem("user-settings", JSON.stringify({ plan_tree_view: "timeline" }))
    const { container, unmount } = renderTree(plan())
    expect(container.querySelector("[data-now-line]")).not.toBeNull()
    unmount()

    const landed = plan({ status: "done", summary: summary({ span: { startedMs: START_MS, endedMs: START_MS + 90_000 } }) })
    const { container: landedContainer } = renderTree(landed)
    expect(landedContainer.querySelector("[data-now-line]")).toBeNull()
  })

  it("starts done branches collapsed and others open, and toggles them", () => {
    const merged = branch("merged", { status: "done", agents: [agent("merged-orchestrator")] })
    const running = branch("running", { agents: [agent("running-architect")] })
    renderTree(plan({ branches: [merged, running] }))

    const mergedRow = screen.getByText("spec merged").closest("button")
    expect(mergedRow).toHaveAttribute("aria-expanded", "false")
    expect(screen.getByText("spec running").closest("button")).toHaveAttribute("aria-expanded", "true")
    expect(document.querySelector("[data-agent='merged-orchestrator']")).toBeNull()
    expect(agentRow("running-architect")).toBeInTheDocument()

    fireEvent.click(mergedRow!)
    expect(agentRow("merged-orchestrator")).toBeInTheDocument()
    expect(screen.getByText("merged into The plan")).toBeInTheDocument()
  })

  it("shows an agent's figures as unit-bearing values per column without its name, and – for a node without figures", () => {
    const tokens = { input: 3_000, output: 2_000, cacheRead: 10_000, cacheWrite: 5_000 }
    const agents = [agent("coder:t1", { name: "coder one", tokens, cost: 1.5 }), agent("scout:s1", { name: "scout one" })]
    renderTree(plan({ branches: [branch("s1", { agents })] }))

    expect(screen.queryByText("coder one")).toBeNull()
    const figuresOf = (handle: string) =>
      [...agentRow(handle).querySelectorAll("[data-cell='figures'] [data-column]")].map((cell) => [cell.getAttribute("data-column"), cell.textContent])
    expect(figuresOf("coder:t1")).toEqual([["cached", "15.0k"], ["uncached", "3,000"], ["output", "2.0k"]])
    expect(figuresOf("scout:s1").map(([, text]) => text)).toEqual(["–", "–", "–"])
  })

  it("names the figure columns once in a header, and no row repeats their labels", () => {
    const tokens = { input: 886, output: 258_600, cacheRead: 33_900_000, cacheWrite: 0 }
    const tree = plan({
      summary: summary({ span: { startedMs: START_MS, endedMs: null }, tasksDone: 8, tasksTotal: 9, tokens, cost: 24.96 }),
      branches: [branch("s1", { summary: summary({ tasksDone: 1, tasksTotal: 2, tokens, cost: 1 }), tasks: [task("t1", [agent("coder:t1", { tokens, cost: 24.96 })])] })],
    })
    const { container } = renderTree(tree)

    const header = container.querySelector("[data-cell='figure-header']")
    expect([...header!.children].map((cell) => cell.textContent)).toEqual(["cached", "uncached", "output"])
    const rows = [...container.querySelectorAll("[data-cell='figures']")].map((cell) => cell.parentElement!)
    expect(rows.length).toBeGreaterThan(2)
    for (const row of rows) expect(row.textContent).not.toMatch(/cached|input:|output:|tasks/)
    expect(rows[0].querySelector("[data-column='cached']")).toHaveTextContent("33.9M")
    expect(rows[0].querySelector("[data-column='uncached']")).toHaveTextContent("886")
    expect(rows[0].querySelector("[data-column='output']")).toHaveTextContent("258.6k")
    expect(rows[0].querySelector("[data-column='cost']")).toBeNull()
    expect(container).toHaveTextContent("$24.96")
    expect(rows[0].querySelector("[data-cell='task-count']")).toHaveTextContent(/^8\/9$/)
    expect(rows[1].querySelector("[data-cell='task-count']")).toHaveTextContent(/^1\/2$/)
    expect(rows[0].querySelector("[data-cell='span']")).toHaveTextContent(" · ")
  })

  it("opens an agent's window by handle, and leaves rows inert without a window host", () => {
    const openAgentWindow = vi.fn()
    const tree = plan({ agents: [agent("architect:team/plan", { role: "architect", name: "architect" })] })
    renderTree(tree, openAgentWindow)

    fireEvent.click(agentRow("architect:team/plan"))
    expect(openAgentWindow.mock.calls).toEqual([["architect:team/plan"]])
    cleanup()

    renderTree(tree, null)
    expect(agentRow("architect:team/plan").tagName).not.toBe("BUTTON")
  })

  it("keeps a blocked plan ticking while an agent's span has no end", () => {
    vi.useFakeTimers({ toFake: ["Date", "setInterval", "clearInterval"] })
    vi.setSystemTime(NOW_MS)
    const running = agent("coder:t1", { status: "running", span: { startedMs: START_MS, endedMs: null } })
    renderTree(plan({ status: "blocked", agents: [running] }))
    expect(screen.getByText(/1m 40s/)).toBeInTheDocument()

    act(() => vi.advanceTimersByTime(5_000))
    expect(screen.getByText(/1m 45s/)).toBeInTheDocument()
  })

  it("shows what waits on the owner below the plan row, after the plan title and outside the row", () => {
    renderTree(plan(), vi.fn(), <span>Which port?</span>)

    const title = screen.getByText("The plan", { selector: "span" })
    const question = screen.getByText("Which port?")
    expect(title.compareDocumentPosition(question) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(title.closest("[data-row]")?.contains(question) ?? false).toBe(false)
  })

  it("indents a branch's children one level deeper than the branch, and sibling branches alike", () => {
    const branches = [branch("s1", { agents: [agent("architect:s1")], tasks: [task("t1", [agent("coder:t1")])] }), branch("s2")]
    renderTree(plan({ branches }))

    const rowOf = (text: string) => screen.getByText(text).closest<HTMLElement>("[data-row]")!
    const markLeft = (row: HTMLElement) => parseFloat(row.querySelector<HTMLElement>("[role='img']")!.style.left)
    const textLeft = (row: HTMLElement) => parseFloat(row.querySelector<HTMLElement>("[data-cell='text']")!.style.paddingLeft)
    const [first, second, architect, taskRow, coder] = [rowOf("spec s1"), rowOf("spec s2"), agentRow("architect:s1"), rowOf("task t1"), agentRow("coder:t1")]

    expect(markLeft(second)).toBe(markLeft(first))
    expect(markLeft(architect)).toBeGreaterThan(markLeft(first))
    expect(markLeft(taskRow)).toBe(markLeft(architect))
    expect(markLeft(coder)).toBeGreaterThan(markLeft(taskRow))
    expect(textLeft(architect)).toBeGreaterThan(markLeft(architect))
    expect(textLeft(coder)).toBeGreaterThan(textLeft(taskRow))
  })

  it("shows figures only in the figure columns, every row's in the header's column", () => {
    const tokens = { input: 886, output: 258_600, cacheRead: 33_900_000, cacheWrite: 0 }
    const figures = ["33.9M", "886", "258.6k", "$24.96"]
    const tree = plan({
      summary: summary({ span: { startedMs: START_MS, endedMs: null }, tasksDone: 8, tasksTotal: 9, tokens, cost: 24.96 }),
      agents: [agent("architect:plan", { tokens, cost: 24.96 })],
      branches: [branch("s1", { summary: summary({ tokens, cost: 24.96 }), tasks: [task("t1", [agent("coder:t1", { tokens, cost: 24.96 })])] })],
    })
    const { container } = renderTree(tree)

    const headerColumn = container.querySelector<HTMLElement>("[data-cell='figure-header']")!.style.gridColumn
    const figureCells = [...container.querySelectorAll<HTMLElement>("[data-cell='figures']")]
    expect(figureCells).toHaveLength(4)
    for (const cell of figureCells) {
      expect(cell.style.gridColumn).toBe(headerColumn)
      const rowWithoutFigures = cell.closest("[data-row]")!.cloneNode(true) as HTMLElement
      rowWithoutFigures.querySelector("[data-cell='figures']")!.remove()
      for (const figure of figures) expect(rowWithoutFigures.textContent).not.toContain(figure)
    }
  })
})
