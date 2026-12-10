import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import { describe, expect, it } from "vitest"
import { GRID_GAP_CH, gridOfTree } from "@/features/pi/factoryGrid"
import type { FactoryTree, FactoryTreeHeader, FactoryTreeRow } from "@/lib/domain/factory"

// Every fixture is the published `waves.list` sample's tree or an element of it, with only the fields its case is about overridden.
const SAMPLE_TREE = ANSWER_SAMPLES["waves.list"].tree
const [SAMPLE_ROW] = SAMPLE_TREE.now

function row(id: string, fields: Partial<FactoryTreeRow> = {}): FactoryTreeRow {
  return {
    ...SAMPLE_ROW, id, kind: "task", mark: null, time: null, context: null, tier: null, count: null, type: null,
    name: id, description: "", prefix: "", step: "", facts: [], cost: null, status: "", open: true, detail: null, map: null, rows: [],
    ...fields,
  }
}

const header: FactoryTreeHeader = {
  active: 2, cost: 12.5,
  perTask: { window: { kind: "plans", n: 10 }, plans: 10, tasks: 30, cost: 0.93, allInCost: 1.53, time: 177_000, throughput: 154_000 },
}
const noPerTaskNumbers = { cost: null, allInCost: null, time: null, throughput: null }

function tree(groups: Partial<Omit<FactoryTree, "header">>, treeHeader: FactoryTreeHeader = header): FactoryTree {
  return { ...SAMPLE_TREE, header: treeHeader, now: [], plans: [], history: [], ...groups }
}

describe("gridOfTree of the published waves.list sample", () => {
  it("lays out the sample's tree: its header, Now and Plans open, closed rows and History folded", () => {
    const grid = gridOfTree(SAMPLE_TREE, new Set())
    // The wave's closed `finished` row hides its done task
    const [nowWave] = SAMPLE_TREE.now
    expect(grid.header).toMatchObject({ name: "Factory", description: "", cost: "$9.00", status: "3 active" })
    expect(grid.groups.map((group) => [group.group, group.count, group.open, group.lines.map((line) => line.id)])).toEqual([
      ["now", 1, true, [nowWave.id, ...nowWave.rows.map((child) => child.id)]],
      ["plans", 2, true, ["plans/brainstorm", "plans/plan:agent-factory/waves"]],
      ["history", 1, false, []],
    ])
    const orchestrator = grid.groups[0].lines.find((line) => line.id.startsWith("now/orchestrator:"))!
    expect(orchestrator).toMatchObject({ tier: "big", context: "4k", time: "1m00s", cost: "$1.50", status: "orchestrating" })
  })
})

describe("gridOfTree header", () => {
  it.each([
    ["every per-task number", header, "last 10 plans · $0.93/task · all-in $1.53/task · 2m57s/task · throughput 2m34s/task"],
    ["some per-task numbers", { ...header, perTask: { ...header.perTask, ...noPerTaskNumbers, cost: 0.093, throughput: 3_900_000, plans: 1 } }, "last 1 plan · $0.093/task · throughput 1h05m/task"],
    ["no per-task number", { ...header, perTask: { ...header.perTask, ...noPerTaskNumbers, plans: 0 } }, ""],
  ] as const)("%s", (_name, treeHeader, description) => {
    const { header: line } = gridOfTree(tree({}, treeHeader), new Set())
    expect(line).toMatchObject({ id: "header", name: "Factory", description, cost: "$12.50", status: "2 active", time: "", type: "", count: null, prefix: "" })
  })
})

describe("gridOfTree groups", () => {
  const wave = row("plans/wave:w1", {
    kind: "wave",
    rows: [row("plans/orch", { kind: "orchestrator" }), row("plans/rev", { kind: "reviewer" }), row("plans/task:t1")],
  })
  const factoryTree = tree({
    now: [row("now/wave:w1", { kind: "wave", rows: [row("now/task:t1")] })],
    plans: [row("plans/plan:p", { kind: "plan", open: false, rows: [row("plans/architect:p", { kind: "architect" }), wave] })],
    history: [row("history/wave:w0"), row("history/task:t0")],
  })
  const shape = (toggled: string[]) => gridOfTree(factoryTree, new Set(toggled)).groups.map((group) => ({
    group: group.group, count: group.count, open: group.open, lines: group.lines.map((line) => [line.id, line.lead]),
  }))

  it("opens Now and Plans by default, closes History, nests rows as the factory does", () => {
    expect(shape([])).toEqual([
      { group: "now", count: 1, open: true, lines: [["now/wave:w1", "▾ "], ["now/task:t1", "└─ "]] },
      { group: "plans", count: 1, open: true, lines: [["plans/plan:p", "▸ "]] },
      { group: "history", count: 2, open: false, lines: [] },
    ])
  })

  it("toggles groups and rows by their keys", () => {
    expect(shape(["now", "history", "plans/plan:p", "plans/wave:w1"])).toEqual([
      { group: "now", count: 1, open: false, lines: [] },
      {
        group: "plans", count: 1, open: true, lines: [
          ["plans/plan:p", "▾ "], ["plans/architect:p", "├─ "], ["plans/wave:w1", "└─ ▸ "],
        ],
      },
      { group: "history", count: 2, open: true, lines: [["history/wave:w0", ""], ["history/task:t0", ""]] },
    ])
  })

  it("keeps an empty Now without anything to open and drops empty Plans and History", () => {
    expect(gridOfTree(tree({}), new Set()).groups).toEqual([{ group: "now", label: "Now", count: 0, open: null, lines: [] }])
  })

  it("carries │ below a child that is not last", () => {
    const nested = tree({ now: [row("now/a", { rows: [row("now/b", { rows: [row("now/c")] }), row("now/d")] })] })
    const leads = gridOfTree(nested, new Set()).groups[0].lines.map((line) => line.lead)
    expect(leads).toEqual(["▾ ", "├─ ▾ ", "│  └─ ", "└─ "])
  })
})

describe("gridOfTree cells", () => {
  const { groups } = gridOfTree(tree({
    now: [
      row("now/none", { time: null }),
      row("now/zero", { time: 0 }),
      row("now/minutes", { time: 480_000, context: 42_400 }),
      row("now/minutes and seconds", { time: 177_000 }),
      row("now/hours", { time: 3_900_000, count: { done: 2, total: 5, of: "tasks" } }),
      row("now/architect", { kind: "architect", description: "idle", facts: ["store", "", "goal"] }),
      row("now/wave", { kind: "wave", prefix: "feat(ui)!", description: "grouped tree", step: "waiting for a slot", facts: ["2 tasks"] }),
      row("now/costly", { cost: 1.25 }),
    ],
  }), new Set())
  const line = (id: string) => groups[0].lines.find((candidate) => candidate.id === `now/${id}`)!

  it.each([
    ["none", "time", ""],
    ["zero", "time", "0s"],
    ["minutes", "time", "8m00s"],
    ["minutes and seconds", "time", "2m57s"],
    ["hours", "time", "1h05m"],
    ["minutes", "context", "42k"],
    ["hours", "count", "2/5 tasks"],
    ["architect", "description", "idle · store · goal"],
    ["wave", "prefix", "feat(ui)!"],
    ["wave", "description", "grouped tree · waiting for a slot · 2 tasks"],
    ["costly", "cost", "$1.25"],
  ] as const)("%s %s", (id, cell, expected) => {
    expect(line(id)[cell]).toBe(expected)
  })
})

describe("gridOfTree widths", () => {
  it("takes the 90th percentile name and the longest text of every other column", () => {
    const names = ["a", "bb", "ccc", "dddd", "eeeee", "ffffff", "ggggggg", "hhhhhhhh", "iiiiiiiii", "x".repeat(40)]
    const rows = names.map((name, index) => row(`now/r${index}`, { name, tier: index === 0 ? "big" : null, status: index === 1 ? "building" : "" }))
    rows[2] = { ...rows[2], count: { done: 12, total: 345, of: "tasks" }, context: 1_000 }
    const { widths } = gridOfTree(tree({ now: rows }), new Set())

    // 11 names incl. "Factory" (7): sorted index ceil(9.9)-1 = 9 -> 9
    expect(widths.name).toBe(9)
    expect(widths.status).toBe("building".length)
    expect(widths.cost).toBe("$12.50".length)
    expect(widths.context).toBe("1k".length)
    expect(widths.tier).toBe("12/345 tasks".length - widths.context - GRID_GAP_CH)
  })

  it.each([
    ["no shown line has a prefix", [], 0],
    ["the widest prefix of the open groups", ["history"], "refactor(core)".length],
  ] as const)("prefix width: %s", (_name, toggled, expected) => {
    const prefixed = tree({
      now: [row("now/a")],
      plans: [row("plans/p", { kind: "plan", open: false, rows: [row("plans/w", { prefix: "a-much-longer-prefix(hidden)" })] })],
      history: [row("history/w", { prefix: "refactor(core)" }), row("history/t", { prefix: "fix" })],
    })
    expect(gridOfTree(prefixed, new Set(toggled)).widths.prefix).toBe(expected)
  })

  it("aligns columns across groups: one width over the lines of every open group", () => {
    const { widths } = gridOfTree(tree({ now: [row("now/a", { status: "x" })], plans: [row("plans/b", { status: "reviewing" })] }), new Set())
    expect(widths.status).toBe("reviewing".length)
  })
})
