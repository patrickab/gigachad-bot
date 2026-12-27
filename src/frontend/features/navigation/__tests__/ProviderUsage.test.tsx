// The sidebar's usage section with the app shell's poll: a meter per limit the provider reports, refreshing by hand,
// and the Claude accounts beside Anthropic's name.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, waitFor } from "@testing-library/react"
import { ProviderUsage, ProviderUsagePoll } from "@/features/navigation/ProviderUsage"
import type { ProviderUsageReport } from "@/lib/domain/types"

const api = vi.hoisted(() => ({ fetchProviderUsage: vi.fn<(refresh?: boolean) => Promise<{ reports: ProviderUsageReport[] }>>(),
  fetchClaudeAccounts: vi.fn(), switchClaudeAccount: vi.fn(), removeClaudeAccount: vi.fn(), resetProviderUsage: vi.fn(),
  fetchLogins: vi.fn(), startSignIn: vi.fn(),
  fetchClaudeApiKeys: vi.fn(), saveClaudeApiKey: vi.fn(), removeClaudeApiKey: vi.fn(),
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
  api.fetchClaudeApiKeys.mockReset().mockResolvedValue([])
  sidebarFrame.collapsed = false
  login.hostAccess = false
})
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe("ProviderUsage", () => {
  it("shows every limit of a provider at once and the reset times on demand", async () => {
    const view = renderApp()

    const usage = await view.findByRole("button", { name: "Usage" })
    expect(usage).toHaveTextContent(/^Usage$/)
    expect(view.queryByText("openai-codex")).not.toBeInTheDocument()

    fireEvent.click(usage)
    expect(view.queryByText("ollama")).not.toBeInTheDocument()
    const mistral = view.getByRole("button", { name: "mistral" })
    expect(mistral.closest("div.relative")).toHaveTextContent("month5%api100%")
    expect(view.queryByText("in 15d")).not.toBeInTheDocument()

    expect(view.container.querySelector("[style*=width]")).not.toBeNull()
    fireEvent.click(mistral)
    expect(view.getAllByText("in 15d")).toHaveLength(2)
  })

  it("gives each limit its own meter, none for a 5-hour limit the plan lacks", async () => {
    api.fetchProviderUsage.mockResolvedValue({ reports: [
      { provider: "anthropic", account: null, no_limits: false, windows: [{ id: "7d", percent: 66, resets_in_minutes: 6000 }] },
    ] })
    const view = renderApp()

    fireEvent.click(await view.findByText("Usage"))
    expect(view.getByText("66%")).toBeVisible()
    expect(view.queryByText("5h")).not.toBeInTheDocument()
    // A meter is the only element with a set width.
    expect([...view.container.querySelectorAll<HTMLElement>("[style*=width]")].map((bar) => bar.style.width)).toEqual(["66%"])
  })

  it("opens the dashboard outside the sidebar, whose layer lies below a chat's composer", async () => {
    const view = renderApp()
    fireEvent.click(await view.findByRole("button", { name: /dashboard/i }))
    expect(view.container).not.toContainElement(view.getByRole("dialog", { name: "Usage dashboard" }))
  })

  it("refreshes past the server cache and says so when usage cannot be read", async () => {
    const view = renderApp()
    await view.findByRole("button", { name: "Usage" })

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
    fireEvent.click(view.getByRole("button", { name: "Claude accounts" }))
    return view
  }

  it("stay hidden without host access", async () => {
    login.hostAccess = false
    const view = renderApp()
    fireEvent.click(await view.findByText("Usage"))
    fireEvent.click(view.getByRole("button", { name: "anthropic" }))
    expect(view.queryByRole("button", { name: "Claude accounts" })).not.toBeInTheDocument()
    expect(api.fetchClaudeAccounts).not.toHaveBeenCalled()
  })

  const claudeLimits = (view: ReturnType<typeof render>) => view.getByRole("button", { name: "anthropic" }).closest("div.relative")?.querySelector("ul.mt-0\\.5")
  const credit = { account: "me@example.com", key_ending: "wxyz", monthly_usd: 200, renewal_day: 27, spent_usd: 50, renews_at: new Date(Date.now() + 86_400_000).toISOString(), is_exhausted: false }

  it("take an API key each, whose credits become a limit of their own", async () => {
    const view = await openAccounts()
    api.saveClaudeApiKey.mockReset().mockImplementation(async () => { api.fetchClaudeApiKeys.mockResolvedValue([credit]) })
    fireEvent.click(await view.findByRole("button", { name: "API key of me@example.com" }))
    const save = view.getByRole("button", { name: "Save" })
    expect(view.getByLabelText("API key")).toHaveAttribute("type", "password")
    fireEvent.change(view.getByLabelText("API key"), { target: { value: " sk-ant-api03-test " } })
    expect(save).toBeDisabled()
    fireEvent.change(view.getByLabelText("Monthly credit in $"), { target: { value: "200" } })
    fireEvent.change(view.getByLabelText("Day of the month it renews"), { target: { value: "27" } })
    fireEvent.click(save)

    await waitFor(() => expect(view.queryByRole("dialog")).not.toBeInTheDocument())
    expect(api.saveClaudeApiKey).toHaveBeenCalledWith("me@example.com", "sk-ant-api03-test", 200, 27)
    await waitFor(() => expect(claudeLimits(view)).toHaveTextContent("api25%"))
    fireEvent.click(view.getByRole("button", { name: "anthropic" }))
    expect(view.getByText("API: about $50.00 of $200 spent")).toBeVisible()
  })

  it("let a stored API key be removed and say when its credits are gone", async () => {
    api.fetchClaudeApiKeys.mockResolvedValue([{ ...credit, is_exhausted: true }])
    api.removeClaudeApiKey.mockReset().mockImplementation(async () => { api.fetchClaudeApiKeys.mockResolvedValue([]) })
    const view = await openAccounts()
    await waitFor(() => expect(claudeLimits(view)).toHaveTextContent("api100%"))
    fireEvent.click(await view.findByRole("button", { name: "API key of me@example.com" }))
    expect(view.getByText("Key, now …wxyz")).toBeInTheDocument()
    fireEvent.click(view.getByRole("button", { name: "Remove key" }))
    await waitFor(() => expect(claudeLimits(view)).not.toHaveTextContent("api"))
    expect(api.removeClaudeApiKey).toHaveBeenCalledWith("me@example.com")
  })

  it("keep the key of an account without a login removable", async () => {
    api.fetchClaudeApiKeys.mockResolvedValue([{ ...credit, account: "gone@example.com" }])
    api.removeClaudeApiKey.mockReset().mockImplementation(async () => { api.fetchClaudeApiKeys.mockResolvedValue([]) })
    const view = await openAccounts()
    fireEvent.click(await view.findByRole("button", { name: "API key of gone@example.com" }))
    fireEvent.click(view.getByRole("button", { name: "Remove key" }))
    await waitFor(() => expect(view.queryByRole("button", { name: "API key of gone@example.com" })).not.toBeInTheDocument())
    expect(api.removeClaudeApiKey).toHaveBeenCalledWith("gone@example.com")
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
    expect(view.getByTitle("me@example.com").closest("[aria-current]")).not.toBeNull()
  })

  it("spends a banked reset of the account in use only after asking", async () => {
    api.fetchProviderUsage.mockResolvedValue({ reports: [{ provider: "anthropic", account: null, no_limits: false,
      windows: [{ id: "5h", percent: 99, resets_in_minutes: 60 }], resets: [{ id: "launch-1", kind: "full", count: 2, ends_at: null }] }] })
    api.resetProviderUsage.mockReset().mockResolvedValue("reset")
    const view = renderApp()
    fireEvent.click(await view.findByText("Usage"))
    fireEvent.click(view.getByRole("button", { name: "anthropic" }))
    fireEvent.click(await view.findByRole("button", { name: /Use full reset/ }))
    expect(api.resetProviderUsage).not.toHaveBeenCalled()

    fireEvent.click(view.getByRole("button", { name: "Yes" }))
    expect(await view.findByText("Limits reset")).toBeVisible()
    expect(api.resetProviderUsage).toHaveBeenCalledWith("me@example.com", "launch-1", expect.stringMatching(/^[\w-]{1,64}$/))
    expect(api.fetchProviderUsage).toHaveBeenLastCalledWith(true)
  })

  it("repeats the request id until Anthropic settles the claim, and keeps the outcome once the reset is gone", async () => {
    const report = (resets?: unknown[]) => ({ reports: [{ provider: "anthropic", account: null, no_limits: false,
      windows: [{ id: "5h", percent: 99, resets_in_minutes: 60 }], resets }] as ProviderUsageReport[] })
    api.fetchProviderUsage.mockResolvedValue(report([{ id: "launch-2", kind: "full", count: 1, ends_at: null }]))
    api.resetProviderUsage.mockReset().mockRejectedValueOnce(new Error("timed out")).mockResolvedValueOnce("unavailable")
      .mockImplementationOnce(async () => { api.fetchProviderUsage.mockResolvedValue(report()); return "reset" })
    const view = renderApp()
    fireEvent.click(await view.findByText("Usage"))
    fireEvent.click(view.getByRole("button", { name: "anthropic" }))
    const spend = async () => {
      fireEvent.click(await view.findByRole("button", { name: /Use full reset/ }))
      fireEvent.click(view.getByRole("button", { name: "Yes" }))
    }

    await spend()
    expect(await view.findByRole("alert")).toHaveTextContent("timed out")
    fireEvent.click(view.getByRole("button", { name: "No" }))
    await spend()
    expect(await view.findByText("Not confirmed, try again")).toBeVisible()
    await spend()
    await waitFor(() => expect(view.queryByRole("button", { name: /Use full reset/ })).not.toBeInTheDocument())
    expect(view.getByText("Limits reset")).toBeVisible()
    expect(new Set(api.resetProviderUsage.mock.calls.map((call) => call[2])).size).toBe(1)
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
    expect(await view.findByTitle("team@example.com")).toBeTruthy()
    expect(view.getByRole("button", { name: "Add account" })).toBeTruthy()
  })

  it("asks before it removes one", async () => {
    const view = await openAccounts()
    fireEvent.click(await view.findByRole("button", { name: "Remove team@example.com" }))
    expect(api.removeClaudeAccount).not.toHaveBeenCalled()
    fireEvent.click(view.getByRole("button", { name: "Yes" }))
    await waitFor(() => expect(view.queryByTitle("team@example.com")).not.toBeInTheDocument())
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
