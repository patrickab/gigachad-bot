import type { RoleSum, SessionFigures, WaveTable, WaveTableRow } from "agent-factory/answers"
import { describe, expect, it } from "vitest"
import { UNKNOWN_MARK } from "@/lib/domain/factory"
import { nextWaveSort, roleSumCellText, sortedWaveRows, waveCellText, waveColumns, type WaveColumn } from "../waveAnalytics"

function figures(output: number, bashOut?: number): SessionFigures {
  return {
    output: { total: output, reasoning: output / 10, toolArguments: output / 5, text: output / 2 },
    input: { total: output * 10, cacheRead: output * 6, cacheWrite: output * 3, uncached: output },
    tools: bashOut === undefined ? {} : { bash: { calls: 2, outTokens: bashOut, inTokens: bashOut * 2 } },
    failedCalls: 0, turns: 3, peakContext: 1_000, waitingMs: 0,
  }
}

function row(id: string, overrides: Partial<WaveTableRow>): WaveTableRow {
  return { role: "coder", name: id, id, tier: "big", model: null, figures: figures(1_000, 100), wallMs: 60_000, cost: 0.5, ...overrides }
}

// A WaveTable sample: each row is unknown (null) or absent (tool never called) in some column.
const SAMPLE: WaveTable = {
  wave: "w1", tag: "analytics/x", plan: "p", at: "2025-01-01T10:00:00Z",
  rows: [
    row("coder:b", { name: "beta", tier: "small", figures: figures(3_000, 300), cost: 2 }),
    row("reviewer:w1", { role: "reviewer", name: "reviewer", tier: null, figures: null, cost: null }),
    row("coder:a", { name: "alpha", tier: "big", figures: figures(2_000), cost: 1 }),
    row("orchestrator:w1", { role: "orchestrator", name: "orchestrator", tier: "huge", figures: figures(1_000, 200), cost: 0.25 }),
  ],
  byRole: {
    coder: { count: 2, figures: figures(5_000, 300), wallMs: 120_000, cost: 3 },
  },
  flow: { coders: null, longestChain: null, idleMs: 0 },
  estimated: "tool tokens are estimates",
}

const COLUMNS = waveColumns(SAMPLE.rows)
const column = (key: string): WaveColumn => COLUMNS.find((candidate) => candidate.key === key)!
const ids = (rows: WaveTableRow[]) => rows.map((sorted) => sorted.id)

describe("waveColumns", () => {
  it("has identity, tokens by kind, each called tool's out and in, then cost", () => {
    expect(COLUMNS.map((candidate) => candidate.key)).toEqual([
      "role", "name", "id", "tier",
      "output.total", "output.reasoning", "output.toolArguments", "output.text",
      "input.total", "input.cacheRead", "input.cacheWrite", "input.uncached",
      "tool.bash.out", "tool.bash.in", "cost",
    ])
  })
})

describe("sortedWaveRows", () => {
  it("by role both ways, equal values in the answer's order", () => {
    const ascending = sortedWaveRows(SAMPLE.rows, COLUMNS, { key: "role", direction: "asc" })
    const descending = sortedWaveRows(SAMPLE.rows, COLUMNS, { key: "role", direction: "desc" })
    expect(ids(ascending)).toEqual(["coder:b", "coder:a", "orchestrator:w1", "reviewer:w1"])
    expect(ids(descending)).toEqual(["reviewer:w1", "orchestrator:w1", "coder:b", "coder:a"])
  })

  // Per column: the ascending order of the known rows, then the unknown or absent ones in the answer's order.
  it.each([
    ["name", ["coder:a", "coder:b", "orchestrator:w1", "reviewer:w1"], []],
    ["id", ["coder:a", "coder:b", "orchestrator:w1", "reviewer:w1"], []],
    ["tier", ["coder:b", "coder:a", "orchestrator:w1"], ["reviewer:w1"]],
    ["output.total", ["orchestrator:w1", "coder:a", "coder:b"], ["reviewer:w1"]],
    ["input.cacheRead", ["orchestrator:w1", "coder:a", "coder:b"], ["reviewer:w1"]],
    ["tool.bash.out", ["orchestrator:w1", "coder:b"], ["reviewer:w1", "coder:a"]],
    ["cost", ["orchestrator:w1", "coder:a", "coder:b"], ["reviewer:w1"]],
  ])("by %s both ways, unknown last", (key, ascendingKnown, unknown) => {
    const ascending = sortedWaveRows(SAMPLE.rows, COLUMNS, { key, direction: "asc" })
    const descending = sortedWaveRows(SAMPLE.rows, COLUMNS, { key, direction: "desc" })
    expect(ids(ascending)).toEqual([...ascendingKnown, ...unknown])
    expect(ids(descending)).toEqual([...[...ascendingKnown].reverse(), ...unknown])
  })

  it("keeps the answer's order without a sort", () => {
    expect(ids(sortedWaveRows(SAMPLE.rows, COLUMNS, null))).toEqual(SAMPLE.rows.map((sampleRow) => sampleRow.id))
  })
})

describe("nextWaveSort", () => {
  it("starts ascending, then flips on the same column", () => {
    const first = nextWaveSort(null, "cost")
    expect(first).toEqual({ key: "cost", direction: "asc" })
    expect(nextWaveSort(first, "cost")).toEqual({ key: "cost", direction: "desc" })
    expect(nextWaveSort(nextWaveSort(first, "cost"), "cost")).toEqual({ key: "cost", direction: "asc" })
    expect(nextWaveSort(first, "name")).toEqual({ key: "name", direction: "asc" })
  })
})

describe("cell texts", () => {
  const [beta, reviewer, alpha] = SAMPLE.rows

  it("show a row's values as the answer gives them", () => {
    expect(["role", "name", "id", "tier", "output.total", "input.uncached", "tool.bash.out", "tool.bash.in", "cost"].map((key) => waveCellText(beta, column(key))))
      .toEqual(["coder", "beta", "coder:b", "small", "3.0k", "3.0k", "300", "600", "$2.00"])
  })

  it("show unknown figures as the unknown mark and a tool never called as empty", () => {
    expect(waveCellText(reviewer, column("output.total"))).toBe(UNKNOWN_MARK)
    expect(waveCellText(reviewer, column("cost"))).toBe(UNKNOWN_MARK)
    expect(waveCellText(reviewer, column("tier"))).toBe("")
    expect(waveCellText(alpha, column("tool.bash.out"))).toBe("")
  })

  it("show a role's sum as the answer's byRole", () => {
    const coderSum = SAMPLE.byRole.coder as RoleSum
    expect(["role", "name", "output.total", "tool.bash.in", "cost"].map((key) => roleSumCellText("coder", coderSum, column(key))))
      .toEqual(["coder · 2", "", "5.0k", "600", "$3.00"])
  })
})
