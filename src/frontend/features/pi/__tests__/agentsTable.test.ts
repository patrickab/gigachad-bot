import { describe, expect, it } from "vitest"
import type { FactoryAgentRow } from "@/lib/domain/factory"
import { AGENT_COLUMNS, cellText, hiddenToggled, moved, parseAgentsTableView, sortedBy, sortedRows } from "../agentsTable"

function agentRow(id: string, overrides: Partial<FactoryAgentRow> = {}): FactoryAgentRow {
  return {
    id, type: "coder", started: "2025-01-01T10:05:00", time: 90_000, tier: "big", wave: "w/1",
    usage: { input: 1, output: 1, cost: 0.25 }, context: 12_400, cacheHit: 0.876,
    status: "done", active: false, name: id, description: "", ...overrides,
  } as FactoryAgentRow
}

const DEFAULT_VIEW = { sort: null, hidden: [], order: [...AGENT_COLUMNS] }

describe("parseAgentsTableView", () => {
  it.each([
    ["undefined", undefined, DEFAULT_VIEW],
    ["a string", "x", DEFAULT_VIEW],
    ["unknown and repeated ids", { order: ["cost", "bogus", "cost"], hidden: ["tier", "tier", "nope"] },
      { sort: null, hidden: ["tier"], order: ["cost", ...AGENT_COLUMNS.filter((column) => column !== "cost")] }],
    ["missing columns", { order: ["status", "started"] },
      { sort: null, hidden: [], order: ["status", "started", ...AGENT_COLUMNS.filter((column) => column !== "status" && column !== "started")] }],
    ["bad sort", { sort: { column: "cost", direction: "up" } }, DEFAULT_VIEW],
    ["good sort", { sort: { column: "cost", direction: "desc" } }, { ...DEFAULT_VIEW, sort: { column: "cost", direction: "desc" } }],
  ])("%s", (_name, raw, expected) => {
    expect(parseAgentsTableView(raw)).toEqual(expected)
  })
})

describe("view changes", () => {
  it("sortedBy goes asc, desc, asc and asc on another column", () => {
    const ascending = sortedBy(DEFAULT_VIEW, "time")
    expect(ascending.sort).toEqual({ column: "time", direction: "asc" })
    const descending = sortedBy(ascending, "time")
    expect(descending.sort).toEqual({ column: "time", direction: "desc" })
    expect(sortedBy(descending, "time").sort?.direction).toBe("asc")
    expect(sortedBy(descending, "cost").sort).toEqual({ column: "cost", direction: "asc" })
  })

  it("hiddenToggled hides and shows", () => {
    const hidden = hiddenToggled(DEFAULT_VIEW, "tier")
    expect(hidden.hidden).toEqual(["tier"])
    expect(hiddenToggled(hidden, "tier").hidden).toEqual([])
  })

  it.each([
    ["status", "started", ["status", "started", "time", "type", "tier", "wave", "cost", "context", "cacheHit"]],
    ["started", "tier", ["time", "type", "tier", "started", "wave", "cost", "context", "cacheHit", "status"]],
    ["cost", "cost", [...AGENT_COLUMNS]],
  ] as const)("moved %s before %s", (column, before, expected) => {
    expect(moved(DEFAULT_VIEW, column, before).order).toEqual(expected)
  })
})

describe("sortedRows", () => {
  const rows = [
    agentRow("a", { wave: null, usage: null }),
    agentRow("b", { wave: "w/2", usage: { input: 0, output: 0, cost: 2 } }),
    agentRow("c", { wave: "w/1", usage: { input: 0, output: 0, cost: 1 } }),
    agentRow("d", { wave: "w/1", usage: null }),
  ]
  const ids = (sorted: FactoryAgentRow[]) => sorted.map((row) => row.id)

  it.each([
    [null, ["a", "b", "c", "d"]],
    [{ column: "wave", direction: "asc" }, ["c", "d", "b", "a"]],
    [{ column: "wave", direction: "desc" }, ["b", "c", "d", "a"]],
    [{ column: "cost", direction: "asc" }, ["c", "b", "a", "d"]],
    [{ column: "cost", direction: "desc" }, ["b", "c", "a", "d"]],
  ] as const)("%j", (sort, expected) => {
    expect(ids(sortedRows(rows, sort))).toEqual(expected)
  })
})

describe("cellText", () => {
  const nullRow = agentRow("n", { wave: null, usage: null, context: null, cacheHit: null })
  it.each([
    ["started", agentRow("r"), "01.01. 10:05"],
    ["time", agentRow("r"), "1m30s"],
    ["cost", agentRow("r"), "$0.25"],
    ["context", agentRow("r"), "12k"],
    ["cacheHit", agentRow("r"), "88%"],
    ["wave", agentRow("r"), "w/1"],
    ["status", agentRow("r"), "done"],
    ["cost", nullRow, ""],
    ["context", nullRow, ""],
    ["cacheHit", nullRow, ""],
    ["wave", nullRow, ""],
  ] as const)("%s", (column, row, expected) => {
    expect(cellText(row, column)).toBe(expected)
  })
})
