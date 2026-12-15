// The Analytics tab over the shared insights fixtures: scopes, problem lines, outlier clicks, unknown figures and the
// placement of the metrics views (with metrics in each scope, and without them from an older factory).
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { INSIGHTS_SAMPLE_ALL, INSIGHTS_SAMPLE_WAVE } from "@/lib/domain/__tests__/insightsSample"

const api = vi.hoisted(() => ({ callFactory: vi.fn<(action: string, params: Record<string, unknown>) => Promise<unknown>>() }))
vi.mock("@/lib/backend/api", () => api)

import { AgentWindowContext } from "../agentWindow"
import { WaveAnalytics } from "../WaveAnalytics"

const WAVES = [{ id: "wave0001", tag: "insights/spec-27" }]

beforeEach(() => {
  api.callFactory.mockReset().mockImplementation(async (_action, params) => (params.wave ? INSIGHTS_SAMPLE_WAVE : INSIGHTS_SAMPLE_ALL))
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
    expect(within(headline).getByLabelText("Cost").textContent).toBe("$5.30")
    expect(screen.getByRole("region", { name: "Trend" })).toBeTruthy()
    expect(screen.queryByText(/^Agents of /)).toBeNull()
    expect(api.callFactory).toHaveBeenCalledWith("insights", {})
  })

  it("asks for the chosen wave, hides the trend and shows the collapsed drill-down", async () => {
    renderAnalytics()
    await screen.findByRole("region", { name: "Trend" })

    fireEvent.click(screen.getByRole("button", { name: "Scope" }))
    fireEvent.click(screen.getByRole("option", { name: "insights/spec-27" }))

    await waitFor(() => expect(api.callFactory).toHaveBeenCalledWith("insights", { wave: "wave0001" }))
    await waitFor(() => expect(screen.queryByRole("region", { name: "Trend" })).toBeNull())
    expect(screen.getByRole("region", { name: "Headline" })).toBeTruthy()
    const drillDown = screen.getByText("Agents of insights/spec-27").closest("details")!
    expect(drillDown.open).toBe(false)
    expect(api.callFactory).not.toHaveBeenCalledWith("waves.table", expect.anything())
  })

  it.each([
    ["an unknown version", () => api.callFactory.mockResolvedValue({ ...INSIGHTS_SAMPLE_ALL, version: 99 })],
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

    fireEvent.click(within(outliers).getByText("parser"))

    expect(openAgentWindow).toHaveBeenCalledWith("coder:c0ffee01")
  })

  it("shows a null figure as unknown", async () => {
    renderAnalytics()
    const roles = await screen.findByRole("table", { name: "Roles" })

    const scoutRow = within(roles).getByText("scout").closest("tr")!
    const cells = within(scoutRow).getAllByRole("cell").map((cell) => cell.textContent)
    expect(cells[2]).toBe("unknown")
  })

  it("notes the agents without figures", async () => {
    renderAnalytics()

    expect(await screen.findByText(/^2 agents without figures/)).toBeTruthy()
  })

  it("shows the metrics views for all waves, with specifications and the coverage note", async () => {
    renderAnalytics()
    const blockers = await screen.findByRole("region", { name: "What held it up" })

    expect(within(screen.getByRole("region", { name: "Where the money went" })).getByText("Launch context")).toBeTruthy()
    expect(within(blockers).getByText("Failed calls")).toBeTruthy()
    expect(within(blockers).getByText("Errors", { exact: false })).toBeTruthy()
    expect(within(screen.getByRole("region", { name: "Specifications" })).getByRole("table", { name: "Specifications" })).toBeTruthy()
    expect(screen.getByText(/cover 2 of 3 waves/)).toBeTruthy()
  })

  it("shows the metrics views for one wave, without specifications or a coverage note", async () => {
    api.callFactory.mockImplementation(async () => INSIGHTS_SAMPLE_WAVE)
    renderAnalytics()
    const blockers = await screen.findByRole("region", { name: "What held it up" })

    expect(within(screen.getByRole("region", { name: "Where the money went" })).getByText("Launch context")).toBeTruthy()
    expect(within(blockers).getByText("Failed calls")).toBeTruthy()
    expect(screen.queryByRole("region", { name: "Specifications" })).toBeNull()
    expect(screen.queryByText(/waves\.$/)).toBeNull()
  })

  it("keeps the existing views and shows one not-reported line for an answer without metrics", async () => {
    const answerWithoutMetrics = Object.fromEntries(Object.entries(INSIGHTS_SAMPLE_ALL).filter(([key]) => key !== "metrics"))
    api.callFactory.mockResolvedValue(answerWithoutMetrics)
    renderAnalytics()

    expect(await screen.findByText(/does not report .* yet/)).toBeTruthy()
    for (const existing of ["Headline", "Where the money went", "Where the time went", "Outliers", "Trend"]) {
      expect(screen.getByRole("region", { name: existing })).toBeTruthy()
    }
    expect(screen.queryByRole("region", { name: "What held it up" })).toBeNull()
    expect(screen.queryByRole("region", { name: "Specifications" })).toBeNull()
    expect(screen.queryByText("Launch context")).toBeNull()
  })

  it("draws an outlier as a point on its role's row in box mode", async () => {
    const openAgentWindow = vi.fn()
    renderAnalytics(openAgentWindow)
    await screen.findByRole("region", { name: "Headline" })
    expect(screen.queryByRole("button", { name: /^parser: / })).toBeNull()

    for (const toggle of screen.getAllByRole("button", { name: "Box plots" })) fireEvent.click(toggle)
    fireEvent.click(screen.getByRole("button", { name: /^parser: / }))

    expect(openAgentWindow).toHaveBeenCalledWith("coder:c0ffee01")
  })
})
