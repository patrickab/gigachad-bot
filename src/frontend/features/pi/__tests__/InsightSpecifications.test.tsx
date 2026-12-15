// The specifications table: header-click sort (ascending, descending, off) with nulls last, "not recorded" for nulls, all waves only.
import { afterEach, describe, expect, it } from "vitest"
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import type { InsightsMetrics, SpecificationOutcome } from "@/lib/domain/factoryInsights"
import { NOT_RECORDED } from "../InsightCharts"
import { SpecificationsTable } from "../InsightSpecifications"

afterEach(cleanup)

function specification(title: string, figures: Partial<SpecificationOutcome>): SpecificationOutcome {
  return {
    plan: "p1", specification: `specification-${title}`, title, wave: null, requirements: 3, textChars: 1_000, estimate: "1h",
    repoLines: 20_000, map: { unexplored: 1, stale: 0, check: 0, current: 3, coverage: 0.75 }, cost: 2, durationMs: 60_000,
    rounds: 2, tasks: 3, ...figures,
  }
}

function metricsWith(specifications: SpecificationOutcome[]): InsightsMetrics {
  return {
    coverage: { waves: 1, recorded: 1 }, context: [], runtime: null, gateLanes: [], toolInput: [],
    overhead: { cost: null, costShare: null, output: null, outputShare: null, firstTaskMs: null, firstTaskDistribution: null },
    parallelism: { value: null, distribution: null, codersAverage: null, codersPeak: null },
    failedCalls: { source: "log", tools: [] }, waiting: [], errors: { total: 0, byKind: [], byProvider: [], rows: [] },
    specifications,
  }
}

const SPECIFICATIONS = [
  specification("cheap", { cost: 1 }),
  specification("unpriced", { cost: null }),
  specification("dear", { cost: 5 }),
]

function titlesInOrder(): string[] {
  return screen.getAllByRole("row").slice(1).map((row) => within(row).getAllByRole("cell")[0].textContent ?? "")
}

describe("SpecificationsTable", () => {
  it("sorts by a header click ascending, then descending, then back, nulls last both ways", () => {
    render(<SpecificationsTable metrics={metricsWith(SPECIFICATIONS)} isAllWaves openAgentWindow={null} />)
    const costHeader = screen.getByRole("columnheader", { name: "Cost" })

    fireEvent.click(costHeader)
    expect(titlesInOrder()).toEqual(["cheap", "dear", "unpriced"])
    fireEvent.click(costHeader)
    expect(titlesInOrder()).toEqual(["dear", "cheap", "unpriced"])
    fireEvent.click(costHeader)
    expect(titlesInOrder()).toEqual(["cheap", "unpriced", "dear"])
  })

  it("reads null inputs and outcomes as not recorded", () => {
    const unrecorded = specification("bare", {
      requirements: null, textChars: null, estimate: null, repoLines: null, map: null,
      cost: null, durationMs: null, rounds: null, tasks: null,
    })
    render(<SpecificationsTable metrics={metricsWith([unrecorded])} isAllWaves openAgentWindow={null} />)

    const cells = within(screen.getAllByRole("row")[1]).getAllByRole("cell").slice(1)
    expect(cells.map((cell) => cell.textContent)).toEqual(Array(9).fill(NOT_RECORDED))
  })

  it("renders nothing for one wave or without specifications", () => {
    const { container: oneWave } = render(<SpecificationsTable metrics={metricsWith(SPECIFICATIONS)} isAllWaves={false} openAgentWindow={null} />)
    const { container: empty } = render(<SpecificationsTable metrics={metricsWith([])} isAllWaves openAgentWindow={null} />)

    expect(oneWave.innerHTML).toBe("")
    expect(empty.innerHTML).toBe("")
  })
})
