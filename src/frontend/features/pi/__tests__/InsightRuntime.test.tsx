// The runtime views: nulls read "not recorded", unknown segment and gate kind names show raw, and the gate breakdown expands.
import { afterEach, describe, expect, it } from "vitest"
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import type { GateKind, InsightsMetrics, RuntimeBreakdown, RuntimeSegment } from "@/lib/domain/factoryInsights"
import { RuntimeViews } from "../InsightRuntime"

afterEach(cleanup)

const RUNTIME: RuntimeBreakdown = {
  wallMs: 600_000,
  segments: [
    { segment: "agentsRunning", ms: 400_000, share: 0.67 },
    { segment: "gateRun", ms: 150_000, share: 0.25 },
    { segment: "coffeeBreak" as RuntimeSegment, ms: 50_000, share: 0.08 },
  ],
  gates: [
    { kind: "task", runs: 2, queueMs: 30_000, runMs: 100_000, steps: [{ step: "lint", ms: 40_000 }, { step: "types", ms: 60_000 }] },
    { kind: "nightly" as GateKind, runs: 1, queueMs: 0, runMs: 50_000, steps: [{ step: "suite", ms: 50_000 }] },
  ],
}

function metrics(overrides: Partial<InsightsMetrics>): InsightsMetrics {
  return {
    coverage: { waves: 1, recorded: 1 },
    context: [],
    runtime: RUNTIME,
    gateLanes: [],
    toolInput: [],
    overhead: { cost: null, costShare: null, output: null, outputShare: null, firstTaskMs: null, firstTaskDistribution: null },
    parallelism: { value: 2.5, distribution: null, codersAverage: 1.8, codersPeak: 4 },
    failedCalls: { source: "tables", tools: [] },
    waiting: [],
    errors: { total: 0, byKind: [], byProvider: [], rows: [] },
    specifications: [],
    ...overrides,
  }
}

function renderViews(overrides: Partial<InsightsMetrics> = {}) {
  return render(<RuntimeViews metrics={metrics(overrides)} isAllWaves={false} openAgentWindow={null} />)
}

describe("RuntimeViews", () => {
  it("reads a null runtime and null parallelism figures as not recorded", () => {
    const { container } = renderViews({
      runtime: null,
      parallelism: { value: null, distribution: null, codersAverage: null, codersPeak: null },
    })

    expect(within(screen.getByTitle("wall time").parentElement!).getByText("not recorded")).toBeTruthy()
    expect(container.querySelector('[data-chart="stack"]')).toBeNull()
    const figures = ["Effective parallelism", "Coders running, average", "Coders running, peak"].map((label) => screen.getByLabelText(label).textContent)
    expect(figures).toEqual(["not recorded", "not recorded", "not recorded"])
  })

  it("shows an unknown runtime segment and gate kind by their raw names", () => {
    const { container } = renderViews()

    const segmentLabels = [...container.querySelectorAll('[data-chart="segment"]')].map((segment) => segment.getAttribute("title")!.split(":")[0])
    expect(segmentLabels).toEqual(["agents running", "gate run", "coffeeBreak"])
    fireEvent.click(screen.getByRole("button", { name: "Gate time by kind" }))
    expect(screen.getByRole("rowheader", { name: "nightly" })).toBeTruthy()
  })

  it("lists gate kinds and their steps once expanded", () => {
    renderViews()
    expect(screen.queryByRole("table", { name: "Gate time by kind" })).toBeNull()

    fireEvent.click(screen.getByRole("button", { name: "Gate time by kind" }))

    const table = screen.getByRole("table", { name: "Gate time by kind" })
    const rowLabels = within(table).getAllByRole("row").slice(1).map((row) => row.firstElementChild!.textContent)
    expect(rowLabels).toEqual(["task gate", "lint", "types", "nightly", "suite"])
  })
})
