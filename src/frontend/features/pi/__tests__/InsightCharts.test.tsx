// Unknown values read as unknown, the per-chart box-plot toggle with clickable outliers, trend gaps, and stacked bars.
import { afterEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import { BarChart, DistributionChart, StackedBarChart, TrendChart, type ChartRow, type StackedRow } from "../InsightCharts"

afterEach(cleanup)

const formatValue = (value: number) => `${value}s`

function chartRow(label: string, value: number | null, extra: Partial<ChartRow> = {}): ChartRow {
  return { key: label, label, value, ...extra }
}

function rowLine(label: string): HTMLElement {
  return screen.getByTitle(label).parentElement!
}

describe("BarChart", () => {
  it("shows a null value as unknown and draws no bar for it", () => {
    const { container } = render(<BarChart title="Cost" rows={[chartRow("coder", 4), chartRow("reviewer", null)]} formatValue={formatValue} />)

    expect(within(rowLine("reviewer")).getByText("unknown")).toBeTruthy()
    expect(rowLine("reviewer").querySelector('[data-chart="bar"]')).toBeNull()
    expect(within(rowLine("coder")).getByText("4s")).toBeTruthy()
    expect(container.querySelectorAll('[data-chart="bar"]')).toHaveLength(1)
  })
})

describe("DistributionChart", () => {
  const box = { min: 1, q1: 2, median: 3, q3: 4, max: 9, low: 1, high: 5 }

  it("toggles one chart alone between bars and box plots, whose outlier points call onSelect", () => {
    const onSelect = vi.fn()
    const rows = [
      chartRow("coder", 3, { distribution: box, outliers: [{ key: "coder:a", label: "a", value: 9, onSelect }] }),
      chartRow("reviewer", 2, { distribution: null }),
    ]
    render(
      <>
        <DistributionChart title="Wall time" rows={rows} formatValue={formatValue} />
        <DistributionChart title="Output" rows={rows} formatValue={formatValue} />
      </>,
    )
    const [wallTimeToggle, outputToggle] = screen.getAllByRole("button", { name: "Box plots" })
    expect(screen.queryByRole("button", { name: "a: 9s" })).toBeNull()

    fireEvent.click(wallTimeToggle)

    expect(wallTimeToggle.getAttribute("aria-pressed")).toBe("true")
    expect(outputToggle.getAttribute("aria-pressed")).toBe("false")
    expect(screen.getAllByRole("button", { name: "a: 9s" })).toHaveLength(1)
    expect(within(screen.getAllByTitle("reviewer")[0].parentElement!).getByText("unknown")).toBeTruthy()

    fireEvent.click(screen.getByRole("button", { name: "a: 9s" }))
    expect(onSelect).toHaveBeenCalledTimes(1)

    fireEvent.click(wallTimeToggle)
    expect(screen.queryByRole("button", { name: "a: 9s" })).toBeNull()
  })
})

describe("StackedBarChart", () => {
  const rows: StackedRow[] = [
    { key: "coder", label: "coder", segments: [{ key: "input", label: "Input", value: 6 }, { key: "output", label: "Output", value: 2 }], figure: "42%" },
    { key: "reviewer", label: "reviewer", segments: [{ key: "input", label: "Input", value: 4 }] },
    { key: "scout", label: "scout", segments: null },
  ]

  it("shows null segments as not recorded and draws no bar for them", () => {
    render(<StackedBarChart title="Context" rows={rows} formatValue={formatValue} />)

    expect(within(rowLine("scout")).getByText("not recorded")).toBeTruthy()
    expect(rowLine("scout").querySelector('[data-chart="stack"]')).toBeNull()
  })

  it("scales row lengths to the largest row sum", () => {
    render(<StackedBarChart title="Context" rows={rows} formatValue={formatValue} />)

    const stackWidth = (label: string) => (rowLine(label).querySelector('[data-chart="stack"]') as HTMLElement).style.width
    expect([stackWidth("coder"), stackWidth("reviewer")]).toEqual(["100%", "50%"])
  })

  it("exposes each segment's label and formatted value on hover", () => {
    render(<StackedBarChart title="Context" rows={rows} formatValue={formatValue} />)

    const coderSegments = [...rowLine("coder").querySelectorAll('[data-chart="segment"]')].map((segment) => segment.getAttribute("title"))
    expect(coderSegments).toEqual(["Input: 6s", "Output: 2s"])
  })
})

describe("TrendChart", () => {
  it("leaves a gap at a null point instead of drawing it as 0", () => {
    const points = [1, 2, null, 4, 5].map((value, index) => ({ key: `plan-${index}`, label: `plan-${index}`, value }))
    const { container } = render(<TrendChart title="Cost per task" points={points} formatValue={formatValue} />)

    const lines = [...container.querySelectorAll("polyline")].map((line) => line.getAttribute("points")!.split(" ").length)
    expect(lines).toEqual([2, 2])
    expect(container.querySelectorAll("circle")).toHaveLength(4)
    expect(screen.getByRole("img").getAttribute("aria-label")).toContain("plan-2: unknown")
  })
})
