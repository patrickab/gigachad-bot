// The specifications table: header-click sort (ascending, descending, off) with nulls last, "not recorded" for nulls, none for one wave.
import { afterEach, describe, expect, it } from "vitest"
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import type { SpecificationOutcome } from "agent-factory/answers"
import { NOT_RECORDED } from "../InsightCharts"
import { SpecificationsTable } from "../InsightSpecifications"

afterEach(cleanup)

const INPUTS: NonNullable<SpecificationOutcome["inputs"]> = {
  at: "2025-01-01T10:00:00.000Z", requirements: 3, textChars: 1_000, estimate: "1h",
  repo: { sourceFiles: 40, sourceChars: 20_000, map: { unexplored: 1, stale: 0, check: 0, current: 3 } },
}

function specification(id: string, figures: Partial<SpecificationOutcome>): SpecificationOutcome {
  return { plan: "p1", id, inputs: INPUTS, waves: 1, tasks: 3, rounds: 2, cost: 2, durationMs: 60_000, ...figures }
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
    render(<SpecificationsTable specifications={SPECIFICATIONS} />)
    const costHeader = screen.getByRole("columnheader", { name: "Cost" })

    fireEvent.click(costHeader)
    expect(titlesInOrder()).toEqual(["cheap", "dear", "unpriced"])
    fireEvent.click(costHeader)
    expect(titlesInOrder()).toEqual(["dear", "cheap", "unpriced"])
    fireEvent.click(costHeader)
    expect(titlesInOrder()).toEqual(["cheap", "unpriced", "dear"])
  })

  it("reads null inputs and outcomes as not recorded", () => {
    const unrecorded = specification("bare", { inputs: null, cost: null, durationMs: null })
    render(<SpecificationsTable specifications={[unrecorded]} />)

    const cells = within(screen.getAllByRole("row")[1]).getAllByRole("cell").slice(1).map((cell) => cell.textContent)
    expect(cells).toEqual([...Array(8).fill(NOT_RECORDED), "1", "2", "3"])
  })

  it("renders nothing for one wave (null) or without specifications", () => {
    const { container: oneWave } = render(<SpecificationsTable specifications={null} />)
    const { container: empty } = render(<SpecificationsTable specifications={[]} />)

    expect(oneWave.innerHTML).toBe("")
    expect(empty.innerHTML).toBe("")
  })
})
