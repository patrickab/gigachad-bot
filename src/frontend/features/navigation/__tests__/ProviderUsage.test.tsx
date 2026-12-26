// The sidebar's usage section with the app shell's poll: which quota window leads a row, refreshing by hand,
// and the Claude accounts below Anthropic's row.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, waitFor } from "@testing-library/react"
import { ProviderUsage, ProviderUsagePoll } from "@/features/navigation/ProviderUsage"
import type { ProviderUsageReport } from "@/lib/domain/types"

const api = vi.hoisted(() => ({ fetchProviderUsage: vi.fn<(refresh?: boolean) => Promise<{ reports: ProviderUsageReport[] }>>(),
  fetchClaudeAccounts: vi.fn(), switchClaudeAccount: vi.fn(), removeClaudeAccount: vi.fn(),
  fetchLogins: vi.fn(), startSignIn: vi.fn(),
}))
vi.mock("@/lib/client/api", () => api)
const login = vi.hoisted(() => ({ hostAccess: false }))
vi.mock("@/contexts/SettingsContext", () => ({ useHostAccess: () => login.hostAccess }))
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
  login.hostAccess = false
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

describe("Claude accounts", () => {
  let active: string | null
  let others: string[]

  beforeEach(() => {
    login.hostAccess = true;
    [active, others] = ["me@example.com", ["team@example.com"]]
    api.fetchClaudeAccounts.mockReset().mockImplementation(async () => ({ active, others }))
    api.switchClaudeAccount.mockReset().mockImplementation(async (account: string) => { [active, others] = [account, active ? [active] : []] })
    api.removeClaudeAccount.mockReset().mockImplementation(async () => { others = [] })
    api.fetchLogins.mockReset().mockResolvedValue([{
      id: "claude:account", label: "Claude subscription", state: "signed_out", canSignOut: false, note: null, methods: [{ method: "browser", label: "Browser" }],
    }])
    api.startSignIn.mockReset()
  })

  async function openAccounts() {
    const view = renderApp()
    fireEvent.click(await view.findByText("Usage"))
    fireEvent.click(view.getByRole("button", { name: "anthropic" }))
    return view
  }

  it("stay hidden without host access", async () => {
    login.hostAccess = false
    const view = await openAccounts()
    expect(view.queryByRole("group", { name: "Claude accounts" })).not.toBeInTheDocument()
    expect(api.fetchClaudeAccounts).not.toHaveBeenCalled()
  })

  it("switches on a click and reads the new account's usage past the cache", async () => {
    const view = await openAccounts()
    fireEvent.click(await view.findByRole("button", { name: "Use team@example.com" }))

    expect(await view.findByRole("button", { name: "Use me@example.com" })).toBeVisible()
    expect(api.switchClaudeAccount).toHaveBeenCalledWith("team@example.com")
    expect(api.fetchProviderUsage).toHaveBeenLastCalledWith(true)
  })

  it("keeps the account and says why when a switch fails", async () => {
    api.switchClaudeAccount.mockRejectedValue(new Error("add the account again"))
    const view = await openAccounts()
    fireEvent.click(await view.findByRole("button", { name: "Use team@example.com" }))

    expect(await view.findByRole("alert")).toHaveTextContent("add the account again")
    expect(view.getByText("me@example.com").closest("[aria-current]")).not.toBeNull()
  })

  it("can be switched while the usage of the active one is unavailable", async () => {
    api.fetchProviderUsage.mockResolvedValue({ reports: [{ provider: "anthropic", account: null, no_limits: false, unavailable: true, windows: [] }] })
    const view = await openAccounts()
    expect(await view.findByRole("button", { name: "Use team@example.com" })).toBeEnabled()
  })

  it("can be reached while Pi has no Claude login", async () => {
    api.fetchProviderUsage.mockResolvedValue({ reports: [] })
    active = null
    const view = await openAccounts()
    expect(await view.findByText("team@example.com")).toBeTruthy()
    expect(view.getByRole("button", { name: "Add account" })).toBeTruthy()
  })

  it("asks before it removes one", async () => {
    const view = await openAccounts()
    fireEvent.click(await view.findByRole("button", { name: "Remove team@example.com" }))
    expect(api.removeClaudeAccount).not.toHaveBeenCalled()
    fireEvent.click(view.getByRole("button", { name: "Yes" }))
    await waitFor(() => expect(view.queryByText("team@example.com")).not.toBeInTheDocument())
  })

  it("closes the dialog once the account is added", async () => {
    api.startSignIn.mockImplementation(async () => {
      others = ["new@example.com", "team@example.com"]
      return { state: "done" }
    })
    const view = await openAccounts()
    fireEvent.click(await view.findByRole("button", { name: "Add account" }))
    expect(await view.findByRole("button", { name: "Use new@example.com" })).toBeVisible()
    expect(api.startSignIn).toHaveBeenCalledWith("claude:account", "browser")
    expect(view.queryByRole("dialog")).not.toBeInTheDocument()
  })

  it("lists an account whose sign-in was done only after the dialog closed", async () => {
    const signIn = Promise.withResolvers<{ state: "done" }>()
    api.startSignIn.mockReturnValue(signIn.promise)
    const view = await openAccounts()
    fireEvent.click(await view.findByRole("button", { name: "Add account" }))
    await waitFor(() => expect(api.startSignIn).toHaveBeenCalled())
    fireEvent.keyDown(document, { key: "Escape" })
    await waitFor(() => expect(view.queryByRole("dialog")).not.toBeInTheDocument())

    others = ["new@example.com", "team@example.com"]
    signIn.resolve({ state: "done" })
    expect(await view.findByRole("button", { name: "Use new@example.com" })).toBeVisible()
  })
})
