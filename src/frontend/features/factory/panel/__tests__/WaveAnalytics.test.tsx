// Tests of the factory's analytics page and of its agents table's columns, sorting and cell texts.
import { beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import type { Insights, RoleSum, SessionFigures, WaveTable, WaveTableRow } from "agent-factory/answers"
import { UNKNOWN_MARK } from "@/lib/domain/factory"

const api = vi.hoisted(() => ({ callFactory: vi.fn<(action: string, params: Record<string, unknown>) => Promise<unknown>>() }))
vi.mock("@/lib/client/api", () => api)

import { AgentWindowContext } from "../agentWindow"
import { WaveAnalytics } from "../WaveAnalytics"
import { roleSumCellText, sortedWaveRows, waveCellText, waveColumns, type WaveColumn } from "../waveAnalytics"

const SAMPLE_ALL: Insights = { ...ANSWER_SAMPLES.insights, summary: undefined }
const WAVE_ID = "3f2a91c0-aaaa-4bbb-8ccc-dddddddddddd"
const SCOUT_OUTLIER = "scout:3f2a91c0-4"
const ONE_WAVE = {
  scope: { kind: "wave", wave: WAVE_ID, tag: "factory/w1", plan: "agent-factory/waves" },
  waves: 1,
  lanes: [{ agent: "coder:record", role: "coder", name: "feat: record", startMs: 60_000, endMs: 660_000 }],
  trend: null,
  specifications: null,
} satisfies Partial<Insights>
const SAMPLE_WAVE: Insights = { ...SAMPLE_ALL, ...ONE_WAVE }
/** As answered for waves without recorded facts: null wherever the page has to say so, and the coder figures the sample lacks. */
const UNRECORDED_ALL: Insights = {
  ...SAMPLE_ALL,
  facts: { covered: [], uncovered: [WAVE_ID] },
  context: Object.fromEntries(Object.entries(SAMPLE_ALL.context).map(([role, context]) => [role, { ...context, launch: null }])),
  runtime: { waves: SAMPLE_ALL.runtime.waves.map((wave) => ({ ...wave, breakdown: null })), total: null },
  overhead: { ...SAMPLE_ALL.overhead, firstTask: { median: 480_000, waves: [{ wave: WAVE_ID, tag: "factory/w1", ms: 480_000 }] } },
  parallelism: { ...SAMPLE_ALL.parallelism, waves: SAMPLE_ALL.parallelism.waves.map((wave) => ({ ...wave, codersAverage: 0.9, codersPeak: 3 })) },
  probes: null,
  errors: null,
  specifications: SAMPLE_ALL.specifications!.map((specification) => ({ ...specification, inputs: null, cost: null })),
  measures: undefined,
  comparison: undefined,
  handOvers: undefined,
}
const UNRECORDED_WAVE: Insights = { ...UNRECORDED_ALL, ...ONE_WAVE, failures: null }
const OTHER_WAVE = { wave: "other-wave", tag: "plan/other", figure: "$9.00" }
const SAMPLE_SUMMARY: Insights = {
  ...SAMPLE_ALL,
  summary: {
    from: "2025-03-24T12:00:00.000Z", baselineFrom: "2025-02-24T12:00:00.000Z", recentTasks: 30, baselineTasks: 40, isTooSmall: false, isBaselineTooSmall: false,
    findings: [
      { key: "costPerTask", tone: "worse", title: "A merged task costs $3.00, 50% more than before", detail: "Before: $2.00.", waves: [OTHER_WAVE] },
      { key: "taskTime", tone: "better", title: "A typical task takes 2.0 min, 50% less than before", detail: "Before: 4.0 min.", waves: [] },
    ],
    days: [
      { day: "2025-03-29", tasks: 10, costPerTask: 2, taskMs: 60_000, sentBackShare: null },
      { day: "2025-03-30", tasks: 20, costPerTask: 3.5, taskMs: 120_000, sentBackShare: 0.25 },
    ],
    costliest: [],
  },
  at: "2025-03-31T12:00:00.000Z",
}
const WAVES = [{ id: WAVE_ID, tag: "factory/w1" }]

beforeEach(() => {
  api.callFactory.mockReset().mockImplementation(async (_action, params) => (params.wave ? SAMPLE_WAVE : SAMPLE_ALL))
})

function renderAnalytics(openAgentWindow: ((handle: string) => void) | null = null) {
  return render(
    <AgentWindowContext.Provider value={openAgentWindow}>
      <WaveAnalytics waves={WAVES} />
    </AgentWindowContext.Provider>,
  )
}

describe("WaveAnalytics", () => {
  it("shows the charts at once for all waves of an answer without a summary, without a drill-down", async () => {
    renderAnalytics()

    const headline = await screen.findByRole("region", { name: "Headline" })
    expect(within(headline).getByLabelText("Cost").textContent).toBe("$12.50")
    expect(screen.queryByText(/^Agents of /)).toBeNull()
    expect(api.callFactory).toHaveBeenCalledWith("insights", {})
  })

  it("asks for the chosen wave, shows its swimlanes, and shows the collapsed drill-down", async () => {
    renderAnalytics()
    await screen.findByRole("region", { name: "Specifications" })

    fireEvent.click(screen.getByRole("button", { name: "Scope" }))
    fireEvent.click(screen.getByRole("option", { name: "factory/w1" }))

    await waitFor(() => expect(api.callFactory).toHaveBeenCalledWith("insights", { wave: WAVE_ID }))
    await waitFor(() => expect(screen.queryByRole("region", { name: "Specifications" })).toBeNull())
    expect(screen.getByRole("figure", { name: "Swimlanes" })).toBeTruthy()
    expect(screen.queryByRole("region", { name: "Specifications" })).toBeNull()
    const drillDown = screen.getByText("Agents of factory/w1").closest("details")!
    expect(drillDown.open).toBe(false)
    expect(api.callFactory).not.toHaveBeenCalledWith("waves.table", expect.anything())
  })

  it("opens with the findings by tone and the daily trend, the charts only once Details is opened", async () => {
    api.callFactory.mockResolvedValue(SAMPLE_SUMMARY)
    renderAnalytics()

    const worse = await screen.findByRole("region", { name: "Got worse" })
    expect(within(worse).getByText("A merged task costs $3.00, 50% more than before")).toBeTruthy()
    expect(within(screen.getByRole("region", { name: "Got better" })).getByText("Before: 4.0 min.")).toBeTruthy()
    expect(screen.queryByRole("region", { name: "Worth knowing" })).toBeNull()
    expect(screen.getByText("Last 7 days, 30 merged tasks, against the 28 days before, 40 merged tasks.")).toBeTruthy()
    expect(within(screen.getByRole("region", { name: "Trend" })).getByText("$3.50")).toBeTruthy()
    expect(screen.queryByRole("region", { name: "Headline" })).toBeNull()

    fireEvent.click(screen.getByText("Details"))
    expect(await screen.findByRole("region", { name: "Headline" })).toBeTruthy()
  })

  it("opens a named wave the session does not hold, and goes back to all waves", async () => {
    api.callFactory.mockImplementation(async (_action, params) => (params.wave ? SAMPLE_WAVE : SAMPLE_SUMMARY))
    renderAnalytics()

    fireEvent.click(await screen.findByRole("button", { name: "plan/other" }))
    await waitFor(() => expect(api.callFactory).toHaveBeenCalledWith("insights", { wave: "other-wave" }))
    expect(await screen.findByText("Agents of plan/other")).toBeTruthy()

    fireEvent.click(screen.getByRole("button", { name: "Back to all waves" }))
    expect(await screen.findByRole("region", { name: "Got worse" })).toBeTruthy()
  })

  it("says why there is no finding", async () => {
    const quiet = { ...SAMPLE_SUMMARY.summary!, findings: [] }
    api.callFactory.mockResolvedValue({ ...SAMPLE_SUMMARY, summary: quiet })
    renderAnalytics()
    expect(await screen.findByText("Nothing stands out.")).toBeTruthy()
    cleanup()

    api.callFactory.mockResolvedValue({ ...SAMPLE_SUMMARY, summary: { ...quiet, isTooSmall: true } })
    renderAnalytics()
    expect(await screen.findByText("Too few merged tasks in the last days to compare.")).toBeTruthy()
    cleanup()

    api.callFactory.mockResolvedValue({ ...SAMPLE_SUMMARY, summary: { ...quiet, isBaselineTooSmall: true } })
    renderAnalytics()
    expect(await screen.findByText("Too few merged tasks in the days before to say what got better or worse.")).toBeTruthy()
    expect(screen.queryByText("Nothing stands out.")).toBeNull()
  })

  it("reads the wave's agents once the table is opened and shows a row per agent", async () => {
    api.callFactory.mockImplementation(async (action, params) => {
      if (action === "waves.table") return SAMPLE
      return params.wave ? SAMPLE_WAVE : SAMPLE_ALL
    })
    renderAnalytics()
    fireEvent.click(screen.getByRole("button", { name: "Scope" }))
    fireEvent.click(screen.getByRole("option", { name: "factory/w1" }))
    const drillDown = screen.getByText("Agents of factory/w1").closest("details")!
    expect(api.callFactory).not.toHaveBeenCalledWith("waves.table", expect.anything())

    fireEvent.click(screen.getByText("Agents of factory/w1"))

    const table = await within(drillDown).findByRole("table", { name: "Agents of analytics/x" })
    expect(api.callFactory).toHaveBeenCalledWith("waves.table", { wave: WAVE_ID })
    const agentRows = [...table.querySelectorAll("tbody tr")].map((agentRow) => [...agentRow.children].slice(0, 3).map((cell) => cell.textContent))
    expect(agentRows).toEqual(SAMPLE.rows.map(({ role, name, id }) => [role, name, id]))
  })

  it("returns the agents table to the answer's order on a column's third press, unknown values last while sorted", async () => {
    api.callFactory.mockImplementation(async (action, params) => {
      if (action === "waves.table") return SAMPLE
      return params.wave ? SAMPLE_WAVE : SAMPLE_ALL
    })
    renderAnalytics()
    fireEvent.click(screen.getByRole("button", { name: "Scope" }))
    fireEvent.click(screen.getByRole("option", { name: "factory/w1" }))
    fireEvent.click(screen.getByText("Agents of factory/w1"))
    const table = await screen.findByRole("table", { name: "Agents of analytics/x" })
    const costHeader = within(table).getByRole("columnheader", { name: "cost" })
    const pressCost = () => {
      fireEvent.click(costHeader)
      const shownIds = [...table.querySelectorAll("tbody tr")].map((agentRow) => agentRow.children[2].textContent)
      return { order: costHeader.getAttribute("aria-sort"), shownIds }
    }

    expect(pressCost()).toEqual({ order: "ascending", shownIds: ["orchestrator:w1", "coder:a", "coder:b", "reviewer:w1"] })
    expect(pressCost()).toEqual({ order: "descending", shownIds: ["coder:b", "coder:a", "orchestrator:w1", "reviewer:w1"] })
    expect(pressCost()).toEqual({ order: null, shownIds: ids(SAMPLE.rows) })

    pressCost()
    fireEvent.click(within(table).getByRole("columnheader", { name: "name" }))
    expect(within(table).getByRole("columnheader", { name: /^name/ }).getAttribute("aria-sort")).toBe("ascending")
    expect(costHeader.getAttribute("aria-sort")).toBeNull()
  })

  it.each([
    ["an unknown version", () => api.callFactory.mockResolvedValue({ ...SAMPLE_ALL, version: 99 })],
    ["a failed call", () => api.callFactory.mockRejectedValue(new Error("unknown action insights"))],
  ])("shows %s as one problem line", async (_case, arrange) => {
    arrange()
    renderAnalytics()

    expect(await screen.findAllByRole("alert")).toHaveLength(1)
    expect(screen.queryByRole("region", { name: "Headline" })).toBeNull()
  })

  it("opens an outlier's agent window on click", async () => {
    const openAgentWindow = vi.fn()
    renderAnalytics(openAgentWindow)
    const outliers = await screen.findByRole("region", { name: "Outliers" })

    fireEvent.click(within(outliers).getByText(SCOUT_OUTLIER, { exact: false }))

    expect(openAgentWindow).toHaveBeenCalledWith(SCOUT_OUTLIER)
  })

  it("draws an outlier as a point on its role's row in box mode", async () => {
    const openAgentWindow = vi.fn()
    renderAnalytics(openAgentWindow)
    await screen.findByRole("region", { name: "Headline" })
    const outlierPoint = { name: new RegExp(`^factory/w1 ${SCOUT_OUTLIER}: `) }
    expect(screen.queryByRole("button", outlierPoint)).toBeNull()

    for (const toggle of screen.getAllByRole("button", { name: "Box plots" })) fireEvent.click(toggle)
    fireEvent.click(screen.getByRole("button", outlierPoint))

    expect(openAgentWindow).toHaveBeenCalledWith(SCOUT_OUTLIER)
  })

  it("shows a null figure as unknown", async () => {
    api.callFactory.mockResolvedValue({ ...SAMPLE_ALL, roles: { ...SAMPLE_ALL.roles, scout: { ...SAMPLE_ALL.roles.scout, cost: null } } })
    renderAnalytics()
    const roles = await screen.findByRole("table", { name: "Roles" })

    const scoutRow = within(roles).getByText("scout").closest("tr")!
    const cells = within(scoutRow).getAllByRole("cell").map((cell) => cell.textContent)
    expect(cells[2]).toBe("unknown")
  })

  it("shows the context, blocker and specification views for all waves, with the coverage note", async () => {
    renderAnalytics()
    const blockers = await screen.findByRole("region", { name: "What held it up" })

    expect(within(screen.getByRole("region", { name: "Where the money went" })).getByText("Launch context")).toBeTruthy()
    expect(within(screen.getByRole("region", { name: "Where the time went" })).getByText("Wall time by part")).toBeTruthy()
    expect(within(blockers).getByText("Failed calls")).toBeTruthy()
    expect(within(blockers).getByText("Waiting share")).toBeTruthy()
    expect(within(screen.getByRole("region", { name: "Specifications" })).getByRole("table", { name: "Specifications" })).toBeTruthy()
    expect(screen.getByText(/cover 1 of 2 waves/)).toBeTruthy()
  })

  it.each([
    ["all waves", UNRECORDED_ALL],
    ["one wave", UNRECORDED_WAVE],
  ])("renders an answer without recorded facts for %s without a problem line", async (_scope, unrecorded) => {
    api.callFactory.mockResolvedValue(unrecorded)
    renderAnalytics()

    const headline = await screen.findByRole("region", { name: "Headline" })
    expect(within(headline).getByLabelText("Cost").textContent).toBe("$12.50")
    expect(screen.queryByRole("alert")).toBeNull()
    expect(within(screen.getByRole("region", { name: "What held it up" })).getAllByText("not recorded").length).toBeGreaterThan(0)
  })
})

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

describe("cell texts", () => {
  const [beta, reviewer, alpha] = SAMPLE.rows

  it("show a row's values as the answer gives them", () => {
    expect(["role", "name", "id", "tier", "output.total", "input.uncached", "tool.bash.out", "tool.bash.in", "cost"].map((key) => waveCellText(beta, column(key))))
      .toEqual(["coder", "beta", "coder:b", "small", "3k", "3k", "300", "600", "$2.00"])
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
      .toEqual(["coder · 2", "", "5k", "600", "$3.00"])
  })
})
