import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { AgentWindowContext } from "../agentWindow"
import { PlanTree } from "../PlanTree"
import type { PlanTree as PlanTreeModel, PlanTreeAgent, PlanTreeBranch, PlanTreeSummary, PlanTreeTask } from "../planTree"

// Every tree is built by hand in the contract's shape (plan-tree-model); the plan's axis runs from START_MS to NOW_MS.
const START_MS = Date.UTC(2025, 0, 1, 12)
const NOW_MS = START_MS + 100_000

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"] })
  vi.setSystemTime(NOW_MS)
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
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

function renderTree(tree: PlanTreeModel, openAgentWindow: ((handle: string) => void) | null = vi.fn()) {
  return render(<AgentWindowContext.Provider value={openAgentWindow}><PlanTree tree={tree} planTitle="The plan" /></AgentWindowContext.Provider>)
}

/** The bar of the agent row showing `name`. */
function barOf(name: string): HTMLElement {
  const row = screen.getByText(name).closest("button")
  const bar = row?.querySelector<HTMLElement>("[data-bar]")
  if (!bar) throw new Error(`no bar on the row of ${name}`)
  return bar
}

describe("PlanTree", () => {
  it("places bars by their span on the plan's axis, a running bar reaching now with a live end", () => {
    const ended = agent("ended", { span: { startedMs: START_MS + 20_000, endedMs: START_MS + 50_000 } })
    const running = agent("running", { status: "running", span: { startedMs: START_MS + 60_000, endedMs: null } })
    renderTree(plan({ branches: [branch("s1", { tasks: [task("t1", [ended, running])] })] }))

    expect(barOf("ended").style).toMatchObject({ left: "20%", width: "30%" })
    expect(barOf("running").style).toMatchObject({ left: "60%", width: "40%" })
    expect(barOf("ended").querySelector("[aria-label='Live']")).toBeNull()
    expect(barOf("running").querySelector("[aria-label='Live']")).not.toBeNull()
  })

  it("draws the now line only while the plan runs", () => {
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
    expect(screen.queryByText("merged-orchestrator")).toBeNull()
    expect(screen.getByText("running-architect")).toBeInTheDocument()

    fireEvent.click(mergedRow!)
    expect(screen.getByText("merged-orchestrator")).toBeInTheDocument()
    expect(screen.getByText("merged into The plan")).toBeInTheDocument()
  })

  it("shows no name on orchestrator and reviewer rows", () => {
    const agents = [agent("orchestrator:w1", { role: "orchestrator" }), agent("reviewer:w1", { role: "reviewer" }), agent("coder:t1")]
    const { container } = renderTree(plan({ branches: [branch("s1", { agents })] }))

    const names = [...container.querySelectorAll("[data-cell='name']")].map((cell) => cell.textContent)
    expect(names).toEqual(["", "", "coder:t1"])
  })

  it("opens an agent's window by handle, and leaves rows inert without a window host", () => {
    const openAgentWindow = vi.fn()
    const tree = plan({ agents: [agent("architect:team/plan", { role: "architect", name: "architect" })] })
    renderTree(tree, openAgentWindow)

    fireEvent.click(screen.getByText("architect", { selector: "[data-cell='name']" }))
    expect(openAgentWindow.mock.calls).toEqual([["architect:team/plan"]])
    cleanup()

    renderTree(tree, null)
    expect(screen.getByText("architect", { selector: "[data-cell='name']" }).closest("button")).toBeNull()
  })
})
