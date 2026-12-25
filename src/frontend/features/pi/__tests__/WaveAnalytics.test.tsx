// The Analytics tab over the release's `insights` sample and the answers captured from a running factory: scopes,
// problem lines, outlier clicks, unknown figures and the placement of the context, runtime, blocker and specification views;
// and the columns, sorting and cell texts of a wave's agents table.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import type { Insights, RoleSum, SessionFigures, WaveTable, WaveTableRow } from "agent-factory/answers"
import { UNKNOWN_MARK } from "@/lib/domain/factory"
import { CAPTURED_INSIGHTS_ALL, CAPTURED_INSIGHTS_WAVE } from "@/lib/domain/__tests__/insightsCaptured"

const api = vi.hoisted(() => ({ callFactory: vi.fn<(action: string, params: Record<string, unknown>) => Promise<unknown>>() }))
vi.mock("@/lib/client/api", () => api)

import { AgentWindowContext } from "../agentWindow"
import { WaveAnalytics } from "../WaveAnalytics"
import { nextWaveSort, roleSumCellText, sortedWaveRows, waveCellText, waveColumns, type WaveColumn } from "../waveAnalytics"

const SAMPLE_ALL = ANSWER_SAMPLES.insights
const WAVE_ID = "3f2a91c0-aaaa-4bbb-8ccc-dddddddddddd"
const SCOUT_OUTLIER = "scout:3f2a91c0-4"
/** The sample narrowed to one wave the way the factory answers it: lanes instead of trend and specifications. */
const SAMPLE_WAVE: Insights = {
  ...SAMPLE_ALL,
  scope: { kind: "wave", wave: WAVE_ID, tag: "factory/w1", plan: "agent-factory/waves" },
  waves: 1,
  lanes: [{ agent: "coder:record", role: "coder", name: "feat: record", startMs: 60_000, endMs: 660_000 }],
  trend: null,
  specifications: null,
}
const WAVES = [{ id: WAVE_ID, tag: "factory/w1" }]

beforeEach(() => {
  api.callFactory.mockReset().mockImplementation(async (_action, params) => (params.wave ? SAMPLE_WAVE : SAMPLE_ALL))
})
afterEach(cleanup)

function renderAnalytics(openAgentWindow: ((handle: string) => void) | null = null) {
  return render(
    <AgentWindowContext.Provider value={openAgentWindow}>
      <WaveAnalytics waves={WAVES} />
    </AgentWindowContext.Provider>,
  )
}

describe("WaveAnalytics", () => {
  it("shows the headline and the trend for all waves, without a drill-down", async () => {
    renderAnalytics()

    const headline = await screen.findByRole("region", { name: "Headline" })
    expect(within(headline).getByLabelText("Cost").textContent).toBe("$12.50")
    expect(screen.getByRole("region", { name: "Trend" })).toBeTruthy()
    expect(screen.queryByText(/^Agents of /)).toBeNull()
    expect(api.callFactory).toHaveBeenCalledWith("insights", {})
  })

  it("asks for the chosen wave, shows its swimlanes, hides the trend and shows the collapsed drill-down", async () => {
    renderAnalytics()
    await screen.findByRole("region", { name: "Trend" })

    fireEvent.click(screen.getByRole("button", { name: "Scope" }))
    fireEvent.click(screen.getByRole("option", { name: "factory/w1" }))

    await waitFor(() => expect(api.callFactory).toHaveBeenCalledWith("insights", { wave: WAVE_ID }))
    await waitFor(() => expect(screen.queryByRole("region", { name: "Trend" })).toBeNull())
    expect(screen.getByRole("figure", { name: "Swimlanes" })).toBeTruthy()
    expect(screen.queryByRole("region", { name: "Specifications" })).toBeNull()
    const drillDown = screen.getByText("Agents of factory/w1").closest("details")!
    expect(drillDown.open).toBe(false)
    expect(api.callFactory).not.toHaveBeenCalledWith("waves.table", expect.anything())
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
    ["all waves", CAPTURED_INSIGHTS_ALL],
    ["one wave", CAPTURED_INSIGHTS_WAVE],
  ])("renders the answer captured for %s without a problem line", async (_scope, captured) => {
    api.callFactory.mockResolvedValue(captured)
    renderAnalytics()

    const headline = await screen.findByRole("region", { name: "Headline" })
    expect(within(headline).getByLabelText("Cost").textContent).toMatch(/^\$\d/)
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
