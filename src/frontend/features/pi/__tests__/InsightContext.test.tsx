// The context views: null figures read "not recorded", an unknown launch part keeps its raw name, the tool tail sums into "other".
import { afterEach, describe, expect, it } from "vitest"
import { cleanup, render, screen, within } from "@testing-library/react"
import type { ContextRole, InsightsMetrics, LaunchPart } from "@/lib/domain/factoryInsights"
import { ContextViews } from "../InsightContext"

afterEach(cleanup)

const NULL_OVERHEAD = { cost: null, costShare: null, output: null, outputShare: null, firstTaskMs: null, firstTaskDistribution: null }

function metricsWith(overrides: Partial<InsightsMetrics>): InsightsMetrics {
  return {
    coverage: { waves: 1, recorded: 1 },
    context: [],
    runtime: null,
    gateLanes: [],
    toolInput: [],
    overhead: NULL_OVERHEAD,
    parallelism: { value: null, distribution: null, codersAverage: null, codersPeak: null },
    failedCalls: { source: "tables", tools: [] },
    waiting: [],
    errors: { total: 0, byKind: [], byProvider: [], rows: [] },
    specifications: [],
    ...overrides,
  }
}

function renderViews(metrics: InsightsMetrics) {
  return render(<ContextViews metrics={metrics} isAllWaves={false} openAgentWindow={null} />)
}

function chart(title: string): HTMLElement {
  return screen.getByText(title).closest("figure")!
}

function roleLine(chartTitle: string, role: string): HTMLElement {
  return within(chart(chartTitle)).getByTitle(role).parentElement!
}

describe("ContextViews", () => {
  it("reads null medians, launch, cache share and overhead as not recorded and draws no bar for them", () => {
    const unrecorded: ContextRole = { role: "coder", medians: null, cacheShare: null, launch: null }
    renderViews(metricsWith({ context: [unrecorded] }))

    for (const title of ["Context per agent, median tokens", "Launch context"]) {
      expect(within(roleLine(title, "coder")).getByText("not recorded")).toBeTruthy()
      expect(roleLine(title, "coder").querySelector('[data-chart="stack"]')).toBeNull()
    }
    const overhead = chart("Orchestration overhead")
    expect(within(overhead).getAllByText("not recorded")).toHaveLength(2)
    expect(within(overhead).getByText("output not recorded")).toBeTruthy()
  })

  it("shows the cache share as the token bar's figure", () => {
    const recorded: ContextRole = { role: "coder", medians: { uncached: 10, cacheRead: 30, output: 5 }, cacheShare: 0.75, launch: null }
    renderViews(metricsWith({ context: [recorded] }))

    expect(within(roleLine("Context per agent, median tokens", "coder")).getByText("75%")).toBeTruthy()
  })

  it("shows an unknown launch part under its raw name with its exact characters", () => {
    const parts = {
      systemPrompt: { chars: 1200, share: 0.6 },
      brief: { chars: 0, share: 0 },
      map: { chars: 0, share: 0 },
      contracts: { chars: 0, share: 0 },
      other: { chars: 0, share: 0 },
      skills: { chars: 800, share: 0.4 },
    } as Record<LaunchPart, { chars: number; share: number }>
    renderViews(metricsWith({ context: [{ role: "coder", medians: null, cacheShare: null, launch: { agents: 2, parts } }] }))

    const launchLine = roleLine("Launch context", "coder")
    expect(launchLine.querySelector('[title="skills: 800 chars"]')).not.toBeNull()
    expect(launchLine.querySelector('[title="system prompt: 1,200 chars"]')).not.toBeNull()
  })

  it("names the largest tools and sums the rest into one other segment", () => {
    const tools = [
      { tool: "read", inTokens: 40, share: 0.4 },
      { tool: "bash", inTokens: 30, share: 0.3 },
      { tool: "grep", inTokens: 10, share: 0.1 },
      { tool: "find", inTokens: 10, share: 0.1 },
      { tool: "ls", inTokens: 10, share: 0.1 },
    ]
    renderViews(metricsWith({ toolInput: [{ role: "coder", inTokens: 100, tools }] }))

    const segments = [...roleLine("Tool results in input", "coder").querySelectorAll('[data-chart="segment"]')]
    expect(segments.map((segment) => segment.getAttribute("title"))).toEqual(["read: 40%", "bash: 30%", "grep: 10%", "other: 20%"])
  })
})
