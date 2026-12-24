// The sidebar's usage section with the app shell's poll: which quota window leads a row, and refreshing by hand.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, waitFor } from "@testing-library/react"
import { ProviderUsage, ProviderUsagePoll } from "@/features/navigation/ProviderUsage"
import type { ProviderUsageReport } from "@/lib/domain/types"

const api = vi.hoisted(() => ({ fetchProviderUsage: vi.fn<(refresh?: boolean) => Promise<{ reports: ProviderUsageReport[] }>>() }))
vi.mock("@/lib/client/api", () => api)
const sidebarFrame = vi.hoisted(() => ({ collapsed: false, toggleCollapsed: () => {} }))
vi.mock("@/features/navigation/SidebarContext", () => ({ useSidebar: () => sidebarFrame }))

const reports: ProviderUsageReport[] = [
  { provider: "openai-codex", account: "me@example.com", no_limits: false, windows: [
    { id: "5h", percent: 0, resets_in_minutes: 296 }, { id: "7d", percent: 28.4, resets_in_minutes: 9084 },
  ] },
  { provider: "anthropic", account: null, no_limits: false, windows: [{ id: "5h", percent: 91, resets_in_minutes: 30 }] },
  { provider: "mistral", account: null, no_limits: false, windows: [
    { id: "month", percent: 5.04, resets_in_minutes: 15 * 1440 }, { id: "api", percent: 100, resets_in_minutes: 15 * 1440 },
  ] },
  { provider: "ollama", account: null, no_limits: true, windows: [] },
]

/** The app shell's poll beside the sidebar's usage section. */
const renderApp = () => render(<><ProviderUsagePoll /><ProviderUsage /></>)

beforeEach(() => {
  const stored = new Map<string, string>()
  vi.stubGlobal("localStorage", { getItem: (key: string) => stored.get(key) ?? null, setItem: (key: string, value: string) => { stored.set(key, value) } })
  api.fetchProviderUsage.mockReset().mockResolvedValue({ reports })
  sidebarFrame.collapsed = false
})
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe("ProviderUsage", () => {
  it("summarises the lowest primary window and reveals other windows on demand", async () => {
    const view = renderApp()

    expect(await view.findByRole("button", { name: /Usage.*Least used: 0%/ })).toBeVisible()
    expect(view.queryByText("openai-codex")).not.toBeInTheDocument()

    fireEvent.click(view.getByText("Usage"))
    expect(view.getByText("openai-codex")).toBeVisible()
    expect(view.queryByText("28%")).not.toBeInTheDocument()
    expect(view.queryByText("ollama")).not.toBeInTheDocument()

    fireEvent.click(view.getByRole("button", { name: "openai-codex" }))
    expect(view.getByText("in 6d 7h")).toBeVisible()
    expect(view.getByText("28%")).toBeVisible()

    // Mistral has no 5h window: the row leads with its monthly Vibe budget.
    expect(view.getByText("5%")).toBeVisible()
    fireEvent.click(view.getByRole("button", { name: "mistral" }))
    expect(view.getByText("month")).toBeVisible()
    expect(view.getByText("api")).toBeVisible()
    expect(view.getAllByText("in 15d")).toHaveLength(2)
  })

  it("opens the dashboard outside the sidebar, whose layer lies below a chat's composer", async () => {
    const view = renderApp()
    fireEvent.click(await view.findByRole("button", { name: /dashboard/i }))
    expect(view.container).not.toContainElement(view.getByRole("dialog", { name: "Usage dashboard" }))
  })

  it("never leads a row with a weekly window while the 5-hour one is missing", async () => {
    api.fetchProviderUsage.mockResolvedValue({ reports: [
      { provider: "anthropic", account: null, no_limits: false, windows: [{ id: "7d", percent: 66, resets_in_minutes: 6000 }] },
    ] })
    const view = renderApp()

    fireEvent.click(await view.findByText("Usage"))
    expect(view.getByRole("button", { name: "anthropic" })).toHaveTextContent("—")
    expect(view.getByLabelText("Least used: unavailable")).toBeVisible()

    fireEvent.click(view.getByRole("button", { name: "anthropic" }))
    expect(view.getByText("66%")).toBeVisible()
  })

  it("refreshes past the server cache and says so when usage cannot be read", async () => {
    const view = renderApp()
    await view.findByRole("button", { name: /Usage.*Least used: 0%/ })

    api.fetchProviderUsage.mockRejectedValueOnce(new Error("502"))
    fireEvent.click(view.getByRole("button", { name: "Refresh usage" }))

    expect(api.fetchProviderUsage).toHaveBeenLastCalledWith(true)
    expect(await view.findByText("unavailable")).toBeVisible()
    await waitFor(() => expect(view.getByRole("button", { name: "Refresh usage" })).toBeEnabled())
  })
})
