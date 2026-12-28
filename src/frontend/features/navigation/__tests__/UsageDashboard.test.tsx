// The usage window: hosts beside the providers, the breakdown's views, and a failed reload.
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, waitFor, within } from "@testing-library/react"
import { UsageDashboard } from "@/features/navigation/UsageDashboard"
import type { UsageReport } from "@/lib/domain/usageReport"

const api = vi.hoisted(() => ({ fetchUsageReport: vi.fn() }))
vi.mock("@/lib/client", () => api)

const sums = { cost: 3, tokens: 1500, share: 75, inputTokens: 0, outputTokens: 0, cacheReadTokens: 0, cacheWriteTokens: 0, reasoningTokens: 0, recordsCount: 1 }
const desk = { host: "", name: "desk", isCurrent: true, cost: 3, tokens: 1500, share: 75 }
const laptop = { host: "laptop.example.ts.net", name: "laptop", isCurrent: false, cost: 1, tokens: 500, share: 25 }

const report = (hostBreakdown: UsageReport["hostBreakdown"]): UsageReport => ({
  timeRange: "30d",
  granularity: "daily",
  summary: {
    totalCost: 4, totalTokens: 2000, inputTokens: 0, outputTokens: 0, reasoningTokens: 0, cacheReadTokens: 0, cacheWriteTokens: 0,
    cacheSavings: 0, activeDays: 1, tokensPerActiveDay: 2000, cachePercentage: 0, costQuality: { providerReported: 100, modelPriced: 0, unpriced: 0 },
  },
  providers: [{ provider: "anthropic", name: "anthropic", cost: 4, tokens: 2000, share: 100 }],
  timeSeries: [{ date: "2026-12-01", label: "Dec 1", timestamp: 0, totalCost: 4, totalTokens: 2000, byProvider: { anthropic: { cost: 4, tokens: 2000 } } }],
  modelBreakdown: [{ ...sums, model: "claude-opus", provider: "anthropic" }],
  dayBreakdown: [{ ...sums, date: "2026-12-01", label: "Dec 1, 2026" }],
  projectBreakdown: [{ ...sums, project: "/work/alpha", projectName: "alpha", sessionsCount: 1 }],
  hostBreakdown,
  scanInfo: { transcriptsScanned: 2, transcriptsOutsideWindow: 0, usageRecordsCount: 2, durationSeconds: 0, scannedAt: 0 },
})

beforeEach(() => { api.fetchUsageReport.mockReset().mockResolvedValue(report([desk, laptop])) })
afterEach(cleanup)

it("shows each host's part and marks the current one", async () => {
  const view = render(<UsageDashboard />)
  const [first, second] = within(await view.findByRole("region", { name: "Hosts" })).getAllByRole("listitem")
  expect(first).toHaveTextContent("desk (current)$3.0075.0%1.5k")
  expect(second).toHaveTextContent("laptop$1.0025.0%500")
})

it("shortens the total's token figures like the rest of the app", async () => {
  const usage = report([desk])
  Object.assign(usage.summary, { totalTokens: 1_234_000_000, tokensPerActiveDay: 2000 / 3, cacheReadTokens: 1_048_576, inputTokens: 48_200 })
  api.fetchUsageReport.mockResolvedValue(usage)
  const view = render(<UsageDashboard />)
  const total = await view.findByRole("region", { name: "Total" })
  for (const figure of ["1.23B", "667 per active day", "1.05M", "48.2k"]) expect(within(total).getByText(figure)).toBeVisible()
})

it("leaves the hosts out when only one has usage", async () => {
  api.fetchUsageReport.mockResolvedValue(report([desk]))
  const view = render(<UsageDashboard />)
  expect(await view.findByRole("region", { name: "Providers" })).toBeVisible()
  expect(view.queryByRole("region", { name: "Hosts" })).not.toBeInTheDocument()
})

it("breaks the usage down by model, day and project", async () => {
  const view = render(<UsageDashboard />)
  expect(await view.findByText("claude-opus")).toBeVisible()
  fireEvent.click(view.getByRole("button", { name: "Day", pressed: false }))
  expect(view.getByText("Dec 1, 2026")).toBeVisible()
  fireEvent.click(view.getByRole("button", { name: "Project" }))
  expect(view.getByRole("cell", { name: "alpha /work/alpha" })).toBeVisible()
})

it("keeps the last report on screen when a reload fails", async () => {
  const view = render(<UsageDashboard />)
  await view.findByText("$4.00", { selector: "p" })
  api.fetchUsageReport.mockRejectedValue(new Error("backend is away"))
  fireEvent.click(view.getByRole("button", { name: "Refresh usage data" }))
  await waitFor(() => expect(view.getByRole("alert")).toHaveTextContent("backend is away"))
  expect(view.getByText("$4.00", { selector: "p" })).toBeVisible()
})
