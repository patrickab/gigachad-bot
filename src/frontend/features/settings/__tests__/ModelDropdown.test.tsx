import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { ModelDropdown } from "@/features/settings/ModelDropdown"
import type { Login } from "@/lib/client"
import type { ModelsResponse, PiCatalog } from "@/lib/domain/types"

const { fetchPiCatalog, fetchLogins, signOut } = vi.hoisted(() => ({ fetchPiCatalog: vi.fn(), fetchLogins: vi.fn(), signOut: vi.fn() }))
vi.mock("@/lib/client/api", () => ({ fetchPiCatalog, fetchLogins, signOut }))
const access = vi.hoisted(() => ({ host: false }))
vi.mock("@/contexts/SettingsContext", () => ({ useHostAccess: () => access.host }))

const models: ModelsResponse = {
  ollama: ["ollama/gemma4:31b-cloud"],
  providers: [{ label: "Gemini", provider_id: "gemini", models: ["gemini-3.1-pro"] }],
  defaults: { small_model: "ollama/gemma4:31b-cloud", vision_model: "ollama/gemma4:31b-cloud" },
  tab_order: [],
  unavailable: [],
}

const onlineCatalog: PiCatalog = {
  installed: true,
  online: true,
  gateway: "http://127.0.0.1:4000/v1",
  provider_id: "litellm_proxy",
  providers: [{ id: "anthropic", label: "Anthropic", models: [{ id: "anthropic/claude-opus-5", name: "Claude Opus 5", vision: true, context_window: 200000, thinking_levels: ["off", "low", "medium", "high"] }] }],
  error: null,
}

function openSettings() {
  fireEvent.click(screen.getByRole("button", { name: /^Model:/ }))
  fireEvent.click(screen.getByRole("button", { name: "Manage models" }))
}

describe("ModelDropdown sign-ins", () => {
  const login = (name: string, label: string, state: Login["state"]): Login => ({
    id: `provider:${name}`, label, state, canSignOut: state === "signed_in", methods: [{ method: "key", label: "API key" }], note: null,
  })
  const openHostSettings = () => {
    render(<ModelDropdown models={models} selectedModel="" onSelect={vi.fn()} onProvidersChange={vi.fn()} onDefaultsChange={vi.fn()} />)
    openSettings()
  }

  beforeEach(() => {
    access.host = true
    fetchPiCatalog.mockReset().mockResolvedValue(onlineCatalog)
    fetchLogins.mockReset().mockResolvedValue([
      login("anthropic", "Anthropic", "signed_in"), login("mistral", "Mistral", "signed_in"), login("groq", "Groq", "signed_out"),
    ])
    signOut.mockReset().mockResolvedValue(undefined)
  })

  it("marks the providers signed in, also one without models for chats, and finds a further one", async () => {
    openHostSettings()
    expect(await screen.findByRole("button", { name: /Anthropic.*Signed in/ })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: /Mistral.*Signed in/ })).toBeInTheDocument()
    expect(screen.queryByText("Groq")).not.toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Sign in to a provider" }))
    fireEvent.change(screen.getByRole("textbox", { name: "Find a provider" }), { target: { value: "gro" } })
    expect(screen.getByRole("button", { name: "Groq" })).toBeInTheDocument()
  })

  it("asks before signing out, then reads Pi's models past the server's cache", async () => {
    openHostSettings()
    fireEvent.click(await screen.findByRole("button", { name: /Anthropic.*Signed in/ }))
    fireEvent.click(await screen.findByRole("button", { name: "Sign out" }))
    expect(signOut).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole("button", { name: "Yes" }))
    await waitFor(() => expect(fetchPiCatalog).toHaveBeenCalledWith(true))
    expect(signOut).toHaveBeenCalledWith("provider:anthropic")
  })

  it("shows no sign-ins to a login without host access", async () => {
    access.host = false
    openHostSettings()
    expect(await screen.findByText("Anthropic")).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Sign in to a provider" })).not.toBeInTheDocument()
    expect(fetchLogins).not.toHaveBeenCalled()
  })
})

describe("ModelDropdown Pi source", () => {
  beforeEach(() => {
    access.host = false
    fetchPiCatalog.mockReset()
  })

  it("adds a picked Pi model as a proxy-prefixed provider entry", async () => {
    fetchPiCatalog.mockResolvedValue(onlineCatalog)
    const onProvidersChange = vi.fn().mockResolvedValue(undefined)
    render(<ModelDropdown models={models} selectedModel="" onSelect={vi.fn()} onProvidersChange={onProvidersChange} onDefaultsChange={vi.fn()} />)

    openSettings()
    fireEvent.click(await screen.findByText("Anthropic"))
    fireEvent.click(await screen.findByText("claude-opus-5"))

    await waitFor(() => expect(onProvidersChange).toHaveBeenCalled())
    expect(onProvidersChange.mock.calls[0][0]).toEqual([
      { label: "Gemini", provider_id: "gemini", models: ["gemini-3.1-pro"] },
      { label: "Pi", provider_id: "litellm_proxy", source: "pi", models: ["anthropic/claude-opus-5"] },
    ])
  })

  it("removes an already-picked Pi model instead of duplicating it", async () => {
    fetchPiCatalog.mockResolvedValue(onlineCatalog)
    const onProvidersChange = vi.fn().mockResolvedValue(undefined)
    const withPick: ModelsResponse = {
      ...models,
      providers: [...models.providers, { label: "Pi", provider_id: "litellm_proxy", source: "pi", models: ["anthropic/claude-opus-5"] }],
    }
    render(<ModelDropdown models={withPick} selectedModel="" onSelect={vi.fn()} onProvidersChange={onProvidersChange} onDefaultsChange={vi.fn()} />)

    openSettings()
    fireEvent.click(await screen.findByText("1 of 1 added"))
    fireEvent.click(await screen.findByText("claude-opus-5"))

    await waitFor(() => expect(onProvidersChange).toHaveBeenCalled())
    expect(onProvidersChange.mock.calls[0][0][1].models).toEqual([])
  })

  it("narrows only the pick list with pickModels: Manage models still saves the full catalog", async () => {
    fetchPiCatalog.mockResolvedValue({ ...onlineCatalog, installed: false })
    const onProvidersChange = vi.fn().mockResolvedValue(undefined)
    const ollamaOnly = (catalog: ModelsResponse): ModelsResponse => ({ ...catalog, providers: [] })
    render(<ModelDropdown models={models} pickModels={ollamaOnly} selectedModel="" onSelect={vi.fn()} onProvidersChange={onProvidersChange} onDefaultsChange={vi.fn()} />)

    fireEvent.click(screen.getByRole("button", { name: /^Model:/ }))
    expect(screen.queryByRole("button", { name: "Gemini" })).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Manage models" }))
    fireEvent.click(screen.getByRole("button", { name: "Expand Gemini" }))
    fireEvent.change(screen.getByRole("textbox", { name: "Model name" }), { target: { value: "gemini-4" } })
    fireEvent.click(screen.getByRole("button", { name: "Add model" }))

    await waitFor(() => expect(onProvidersChange).toHaveBeenCalledTimes(1))
    expect(onProvidersChange.mock.calls[0][0]).toEqual([{ label: "Gemini", provider_id: "gemini", models: ["gemini-3.1-pro", "gemini-4"] }])
  })

  it("leaves models the gateway does not list out of the pick list, Manage models still shows them", async () => {
    fetchPiCatalog.mockResolvedValue({ ...onlineCatalog, installed: false })
    const withUnlisted: ModelsResponse = {
      ...models,
      providers: [{ label: "Gemini", provider_id: "gemini", models: ["gemini-3.1-pro", "gemini-retired"] }],
      unavailable: ["gemini/gemini-retired"],
    }
    render(<ModelDropdown models={withUnlisted} selectedModel="" onSelect={vi.fn()} onProvidersChange={vi.fn()} onDefaultsChange={vi.fn()} />)

    fireEvent.click(screen.getByRole("button", { name: /^Model:/ }))
    fireEvent.click(screen.getByRole("button", { name: "Gemini" }))
    expect(screen.getAllByRole("menuitemradio").map((row) => row.textContent)).toEqual(["gemini-3.1-pro"])
    fireEvent.click(screen.getByRole("button", { name: "Manage models" }))
    fireEvent.click(screen.getByRole("button", { name: "Expand Gemini" }))
    expect(screen.getByText("gemini-retired")).toBeInTheDocument()
  })
})
