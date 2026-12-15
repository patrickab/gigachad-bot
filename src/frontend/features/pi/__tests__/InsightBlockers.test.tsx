// The blocker views over small metrics fixtures: not-recorded figures, raw unknown kinds, the tool disclosure and agent windows.
import { afterEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import type { ErrorKind, InsightsMetrics } from "@/lib/domain/factoryInsights"
import { BlockerViews, ErrorLogView } from "../InsightBlockers"

afterEach(cleanup)

const TOOL_NAMES = ["bash", "edit", "read", "write", "grep", "find", "ls"]

function metricsWith(overrides: Partial<InsightsMetrics>): InsightsMetrics {
  return {
    coverage: { waves: 2, recorded: 1 },
    context: [],
    runtime: null,
    gateLanes: [],
    toolInput: [],
    overhead: { cost: null, costShare: null, output: null, outputShare: null, firstTaskMs: null, firstTaskDistribution: null },
    parallelism: { value: null, distribution: null, codersAverage: null, codersPeak: null },
    failedCalls: { source: "tables", tools: [] },
    waiting: [],
    errors: { total: 0, byKind: [], byProvider: [], rows: [] },
    specifications: [],
    ...overrides,
  }
}

describe("BlockerViews", () => {
  it("reads a null waiting share as not recorded", () => {
    const metrics = metricsWith({ waiting: [{ role: "coder", waitingMs: null, wallMs: null, share: null, top: [] }] })
    render(<BlockerViews metrics={metrics} isAllWaves={false} openAgentWindow={null} />)

    expect(screen.getByText("not recorded")).toBeTruthy()
    expect(document.querySelector('[data-chart="bar"]')).toBeNull()
  })

  it("shows five tools until the disclosure opens", () => {
    const tools = TOOL_NAMES.map((tool, index) => ({ tool, total: 10 - index, byRole: [{ role: "coder" as const, count: 10 - index }] }))
    render(<BlockerViews metrics={metricsWith({ failedCalls: { source: "log", tools } })} isAllWaves openAgentWindow={null} />)
    const table = screen.getByRole("table", { name: "Failed calls" })
    const toolRowCount = () => within(table).getAllByRole("row").length - 1

    expect(toolRowCount()).toBe(5)
    fireEvent.click(screen.getByRole("button", { expanded: false }))
    expect(toolRowCount()).toBe(TOOL_NAMES.length)
  })

  it("opens a top waiting agent's window", () => {
    const openAgentWindow = vi.fn()
    const waiting = [{
      role: "coder" as const, waitingMs: 60_000, wallMs: 120_000, share: 0.5,
      top: [{ id: "coder:task0001", name: "parser", waitingMs: 60_000, share: 0.5 }],
    }]
    render(<BlockerViews metrics={metricsWith({ waiting })} isAllWaves={false} openAgentWindow={openAgentWindow} />)

    fireEvent.click(screen.getByRole("button", { name: /parser/ }))
    expect(openAgentWindow).toHaveBeenCalledWith("coder:task0001")
  })
})

describe("ErrorLogView", () => {
  it("reads total 0 without recorded waves as not recorded", () => {
    const metrics = metricsWith({ coverage: { waves: 3, recorded: 0 } })
    render(<ErrorLogView metrics={metrics} isAllWaves openAgentWindow={null} />)

    expect(screen.getByText("not recorded")).toBeTruthy()
  })

  it("shows an unknown kind by its raw name and opens an event's agent", () => {
    const openAgentWindow = vi.fn()
    const unknownKind = "quotaExceeded" as ErrorKind
    const errors = {
      total: 3,
      byKind: [{ kind: unknownKind, count: 3 }],
      byProvider: [{ provider: "anthropic", count: 3 }],
      rows: [{
        at: "2025-01-01T12:00:00.000Z", agent: "coder:task0001", name: "parser", role: "coder" as const,
        model: "opus", provider: "anthropic", kind: unknownKind, message: "quota",
      }],
    }
    render(<ErrorLogView metrics={metricsWith({ errors })} isAllWaves={false} openAgentWindow={openAgentWindow} />)

    expect(screen.getAllByText(/quotaExceeded/).length).toBeGreaterThan(0)
    expect(screen.getByText("The newest 1 of 3 events")).toBeTruthy()
    fireEvent.click(screen.getByRole("button", { name: "parser" }))
    expect(openAgentWindow).toHaveBeenCalledWith("coder:task0001")
  })
})
