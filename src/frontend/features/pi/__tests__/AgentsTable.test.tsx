import { cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import type { FactoryAgentRow, FactoryAgentTable } from "@/lib/domain/factory"
import { AgentsTable } from "../AgentsTable"
import { AgentWindowContext } from "../agentWindow"

const SAMPLE_CODER = ANSWER_SAMPLES["waves.list"].agents.rows.find((row) => row.type === "coder")!

/** The published sample's coder row as agent `id` of `type`. */
function agentRow(id: string, type: FactoryAgentRow["type"], time: number, cost: number): FactoryAgentRow {
  return {
    ...SAMPLE_CODER, id, type, started: "2025-01-01T10:00:00", time, wave: "w/1",
    usage: { ...SAMPLE_CODER.usage!, cost }, context: 1000, cacheHit: 0.5,
    status: id, active: false, name: id, description: "",
  }
}

const AGENTS: FactoryAgentTable = {
  rows: [agentRow("r1", "coder", 120_000, 0.5), agentRow("r2", "reviewer", 60_000, 0.2), agentRow("r3", "coder", 180_000, 1)],
  foot: [
    { type: "coder", count: 2, cost: 1.5, time: 300_000 },
    { type: "reviewer", count: 1, cost: 0.2, time: 60_000 },
  ],
  window: { kind: "all" },
  totals: [],
}

const table = () => screen.getByRole("table", { name: "Agents" })
const headLabels = () => within(table()).getAllByRole("columnheader").map((head) => head.textContent)
const head = (label: string) => within(table()).getByRole("columnheader", { name: new RegExp(`^${label}`) })
const statusOrder = () => {
  const statusIndex = headLabels().findIndex((label) => label?.startsWith("status"))
  const bodyRows = within(table()).getAllByRole("row").slice(1, 1 + AGENTS.rows.length)
  return bodyRows.map((row) => within(row).getAllByRole("cell")[statusIndex].textContent)
}

describe("AgentsTable", () => {
  beforeEach(() => {
    const stored = new Map<string, string>()
    vi.stubGlobal("localStorage", {
      getItem: (key: string) => stored.get(key) ?? null,
      setItem: (key: string, value: string) => { stored.set(key, value) },
      removeItem: (key: string) => { stored.delete(key) },
    })
  })
  afterEach(() => {
    cleanup()
    vi.unstubAllGlobals()
  })

  it("sorts, hides, shows, reorders and keeps the view across renders", () => {
    render(<AgentsTable agents={AGENTS} />)

    fireEvent.click(head("time"))
    expect(head("time").getAttribute("aria-sort")).toBe("ascending")
    expect(statusOrder()).toEqual(["r2", "r1", "r3"])
    fireEvent.click(head("time"))
    expect(head("time").getAttribute("aria-sort")).toBe("descending")
    expect(statusOrder()).toEqual(["r3", "r1", "r2"])

    fireEvent.contextMenu(head("tier"))
    expect(headLabels()).not.toContain("tier")
    expect(within(table()).queryByText("big")).toBeNull()
    fireEvent.click(screen.getByRole("button", { name: "tier" }))
    expect(headLabels()).toContain("tier")
    fireEvent.contextMenu(head("wave"))

    fireEvent.dragStart(head("status"))
    fireEvent.drop(head("started"))
    expect(headLabels()[0]).toBe("status")

    const footRows = within(table()).getAllByRole("row").slice(-2)
    expect(footRows.map((row) => row.textContent)).toEqual([
      expect.stringContaining("coder · 2"), expect.stringContaining("reviewer · 1"),
    ])
    expect(footRows[0].textContent).toContain("5m00s")
    expect(footRows[0].textContent).toContain("$1.50")

    cleanup()
    render(<AgentsTable agents={AGENTS} />)
    expect(headLabels()).toEqual(["status", "started", "time ▼", "type", "tier", "cost", "context", "cache hit"])
    expect(statusOrder()).toEqual(["r3", "r1", "r2"])
    expect(screen.getByRole("button", { name: "wave" })).toBeTruthy()
  })

  it("opens an agent's window on click and Enter, only under a window host", () => {
    const openAgentWindow = vi.fn()
    const agents = { ...AGENTS, rows: [agentRow("orchestrator:w1", "orchestrator", 1, 0), agentRow("coder:t1", "coder", 1, 0)] }
    const { unmount } = render(<AgentWindowContext.Provider value={openAgentWindow}><AgentsTable agents={agents} /></AgentWindowContext.Provider>)
    fireEvent.click(screen.getByRole("row", { name: "Open coder:t1" }))
    const orchestratorRow = screen.getByRole("row", { name: "Open orchestrator:w1" })
    orchestratorRow.focus()
    fireEvent.keyDown(orchestratorRow, { key: "Enter" })
    expect(openAgentWindow.mock.calls).toEqual([["coder:t1"], ["orchestrator:w1"]])
    unmount()
    render(<AgentsTable agents={AGENTS} />)
    expect(screen.queryByRole("row", { name: /^Open / })).toBeNull()
  })
})
