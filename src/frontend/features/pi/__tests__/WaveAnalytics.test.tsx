// The Analytics tab over the release's `insights` sample and the answers captured from a running factory: scopes,
// problem lines, outlier clicks, unknown figures and the placement of the context, runtime, blocker and specification views.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { ANSWER_SAMPLES } from "agent-factory/answer-samples"
import type { Insights } from "agent-factory/answers"
import { CAPTURED_INSIGHTS_ALL, CAPTURED_INSIGHTS_WAVE } from "@/lib/domain/__tests__/insightsCaptured"

const api = vi.hoisted(() => ({ callFactory: vi.fn<(action: string, params: Record<string, unknown>) => Promise<unknown>>() }))
vi.mock("@/lib/backend/api", () => api)

import { AgentWindowContext } from "../agentWindow"
import { WaveAnalytics } from "../WaveAnalytics"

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
