import { describe, expect, it } from "vitest"
import { GRID_GAP_CH, gridOfTree } from "@/features/pi/factoryGrid"
import type { FactoryTree, FactoryTreeHeader, FactoryTreeRow } from "@/lib/domain/factory"

function row(id: string, fields: Partial<FactoryTreeRow> = {}): FactoryTreeRow {
  return {
    id, kind: "task", mark: null, time: null, context: null, tier: null, count: null, type: null,
    name: id, description: "", at: null, facts: [], cost: null, status: "", open: true, detail: null, rows: [],
    ...fields,
  }
}

const header: FactoryTreeHeader = {
  time: 3_900_000, count: { done: 1, total: 3, of: "waves" }, cost: 12.5, active: 2, tasks: 4, costPerTask: 3.125, timePerTask: 480_000,
}

function tree(rows: FactoryTreeRow[]): FactoryTree {
  return { header, rows }
}

describe("gridOfTree lines", () => {
  const wave = row("wave:w1", {
    kind: "wave",
    rows: [row("orch", { kind: "orchestrator" }), row("rev", { kind: "reviewer" }), row("task:t1")],
  })
  const factoryTree = tree([
    row("planner:p", { kind: "planner" }),
    row("milestone:m", { kind: "milestone", rows: [wave] }),
    row("finished", { kind: "finished", open: false, rows: [row("task:old")] }),
  ])

  it("draws the header then the open rows depth-first with tree marks and twisties", () => {
    const { lines } = gridOfTree(factoryTree, new Set())
    expect(lines[0]).toMatchObject({
      id: "header", kind: "header", name: "Factory", type: "plan", count: "1/3 waves",
      description: "$3.13/task · 8m/task", cost: "$12.50", status: "2 active", time: "1h05m",
    })
    expect(lines.slice(1).map((line) => [line.id, line.lead, line.open])).toEqual([
      ["planner:p", "", null],
      ["milestone:m", "▾ ", true],
      ["wave:w1", "└─ ▾ ", true],
      ["orch", "   ├─ ", null],
      ["rev", "   ├─ ", null],
      ["task:t1", "   └─ ", null],
      ["finished", "▸ ", false],
    ])
  })

  it("toggling hides the wave's children and shows the finished row's rows", () => {
    const { lines } = gridOfTree(factoryTree, new Set(["wave:w1", "finished"]))
    expect(lines.slice(1).map((line) => [line.id, line.lead])).toEqual([
      ["planner:p", ""],
      ["milestone:m", "▾ "],
      ["wave:w1", "└─ ▸ "],
      ["finished", "▾ "],
      ["task:old", "└─ "],
    ])
  })

  it("carries │ below a child that is not last", () => {
    const nested = tree([row("a", { rows: [row("b", { rows: [row("c")] }), row("d")] })])
    const leads = gridOfTree(nested, new Set()).lines.slice(1).map((line) => line.lead)
    expect(leads).toEqual(["▾ ", "├─ ▾ ", "│  └─ ", "└─ "])
  })
})

describe("gridOfTree cells", () => {
  const at = "2024-05-01T10:00:00"
  const lines = gridOfTree(tree([
    row("none", { time: null }),
    row("zero", { time: 0 }),
    row("minutes", { time: 480_000, context: 42_400 }),
    row("hours", { time: 3_900_000, count: { done: 2, total: 5, of: "tasks" } }),
    row("planner", { kind: "planner", description: "idle", at, facts: ["store", "", "goal"] }),
    row("costly", { cost: 1.25 }),
    row("planned", { kind: "planned" }),
  ]), new Set()).lines
  const line = (id: string) => lines.find((candidate) => candidate.id === id)!

  it.each([
    ["none", "time", ""],
    ["zero", "time", "0s"],
    ["minutes", "time", "8m"],
    ["hours", "time", "1h05m"],
    ["minutes", "context", "42k"],
    ["hours", "count", "2/5 tasks"],
    ["planner", "description", "idle · 10:00 · store · goal"],
    ["costly", "cost", "$1.25"],
    ["planned", "isDim", true],
    ["costly", "isDim", false],
  ] as const)("%s %s", (id, cell, expected) => {
    expect(line(id)[cell]).toBe(expected)
  })
})

describe("gridOfTree widths", () => {
  it("takes the 90th percentile name and the longest text of every other column", () => {
    const names = ["a", "bb", "ccc", "dddd", "eeeee", "ffffff", "ggggggg", "hhhhhhhh", "iiiiiiiii", "x".repeat(40)]
    const rows = names.map((name, index) => row(`r${index}`, { name, tier: index === 0 ? "big" : null, status: index === 1 ? "building" : "" }))
    rows[2] = { ...rows[2], count: { done: 12, total: 345, of: "tasks" }, context: 1_000 }
    const { lines, widths } = gridOfTree(tree(rows), new Set())

    // 11 names incl. "Factory" (7): sorted index ceil(9.9)-1 = 9 -> 9
    expect(lines).toHaveLength(11)
    expect(widths.name).toBe(9)
    expect(widths.status).toBe("building".length)
    expect(widths.cost).toBe("$12.50".length)
    expect(widths.context).toBe("1k".length)
    expect(widths.tier).toBe("12/345 tasks".length - widths.context - GRID_GAP_CH)
  })
})
