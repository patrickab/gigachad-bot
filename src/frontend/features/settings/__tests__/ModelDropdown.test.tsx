// The model picker over a stubbed backend: choosing models, managing providers and what runs in a preview.
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { ModelDropdown } from "@/features/settings/ModelDropdown"
import { resetResources, type Login } from "@/lib/client"
import type { ModelsResponse, PiCatalog } from "@/lib/domain/types"

const { fetchPiCatalog, fetchLogins, signOut } = vi.hoisted(() => ({ fetchPiCatalog: vi.fn(), fetchLogins: vi.fn(), signOut: vi.fn() }))
const previewApi = vi.hoisted(() => ({ fetchPreviewModels: vi.fn(), pickPreviewModel: vi.fn() }))
vi.mock("@/lib/client/api", () => ({ fetchPiCatalog, fetchLogins, signOut, ...previewApi }))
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

describe("ModelDropdown in a preview", () => {
  const CHEAP = "mistral/deepseek"
  const served: ModelsResponse = {
    ...models,
    providers: [{ label: "Pi", provider_id: "litellm_proxy", source: "pi", models: ["anthropic/claude-opus-5", CHEAP] }],
  }
  const show = (selectedModel: string, onSelect = vi.fn()) => {
    render(<ModelDropdown models={served} selectedModel={selectedModel} onSelect={onSelect} onProvidersChange={vi.fn()} onDefaultsChange={vi.fn()} />)
    return onSelect
  }
  const pickOpus = () => {
    fireEvent.click(screen.getByText("Anthropic"))
    fireEvent.click(screen.getByRole("menuitemradio", { name: "claude-opus-5" }))
  }

  beforeEach(() => {
    resetResources()
    vi.stubEnv("NEXT_PUBLIC_BASE_PATH", "/preview/8135")
    previewApi.fetchPreviewModels.mockReset().mockResolvedValue({ model: CHEAP, picked: [] })
    previewApi.pickPreviewModel.mockReset().mockResolvedValue({ model: CHEAP, picked: ["anthropic/claude-opus-5"] })
  })
  afterEach(() => { vi.unstubAllEnvs() })

  it("shows the cheap model for a stored one nobody picked, and the stored one once it was picked", async () => {
    show("litellm_proxy/anthropic/claude-opus-5")
    expect(await screen.findByRole("button", { name: `Model: ${CHEAP}` })).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: `Model: ${CHEAP}` }))
    pickOpus()
    expect(await screen.findByRole("button", { name: "Model: anthropic/claude-opus-5" })).toBeInTheDocument()
  })

  it("shows the cheap model for a stored one the catalog does not know", async () => {
    show("m")
    expect(await screen.findByRole("button", { name: `Model: ${CHEAP}` })).toBeInTheDocument()
  })

  it("selects a model only after the preview may run it", async () => {
    const allowed = Promise.withResolvers<unknown>()
    previewApi.pickPreviewModel.mockReturnValue(allowed.promise)
    const onSelect = show(`litellm_proxy/${CHEAP}`)
    await waitFor(() => expect(previewApi.fetchPreviewModels).toHaveBeenCalled())
    await act(async () => {})
    fireEvent.click(screen.getByRole("button", { name: `Model: ${CHEAP}` }))
    pickOpus()
    expect(onSelect).not.toHaveBeenCalled()
    allowed.resolve({ model: CHEAP, picked: ["anthropic/claude-opus-5"] })
    await waitFor(() => expect(onSelect).toHaveBeenCalledWith("litellm_proxy/anthropic/claude-opus-5"))
  })

  it("registers a pick made before the preview said what runs", async () => {
    previewApi.fetchPreviewModels.mockReturnValue(new Promise(() => {}))
    const onSelect = show(`litellm_proxy/${CHEAP}`)
    fireEvent.click(screen.getByRole("button", { name: `Model: ${CHEAP}` }))
    pickOpus()
    await waitFor(() => expect(onSelect).toHaveBeenCalledWith("litellm_proxy/anthropic/claude-opus-5"))
    expect(previewApi.pickPreviewModel).toHaveBeenCalledWith("litellm_proxy/anthropic/claude-opus-5")
  })

  it("treats an Ollama model like any other: the cheap one runs until it is picked", async () => {
    const local = "ollama/gemma4:31b-cloud"
    previewApi.pickPreviewModel.mockResolvedValue({ model: CHEAP, picked: [local] })
    const onSelect = show(local)
    fireEvent.click(await screen.findByRole("button", { name: `Model: ${CHEAP}` }))
    fireEvent.click(screen.getByText("Ollama"))
    fireEvent.click(screen.getByRole("menuitemradio", { name: /gemma4/ }))
    await waitFor(() => expect(onSelect).toHaveBeenCalledWith(local))
    expect(previewApi.pickPreviewModel).toHaveBeenCalledWith(local)
    expect(await screen.findByRole("button", { name: /^Model: .*gemma4/ })).toBeInTheDocument()
  })

  it("shows what runs as default model and registers a pick there", async () => {
    const onDefaultsChange = vi.fn().mockResolvedValue(undefined)
    const opus = "litellm_proxy/anthropic/claude-opus-5"
    render(<ModelDropdown models={{ ...served, defaults: { small_model: opus, vision_model: opus } }} selectedModel={opus} onSelect={vi.fn()} onProvidersChange={vi.fn()} onDefaultsChange={onDefaultsChange} />)
    fireEvent.click(await screen.findByRole("button", { name: `Model: ${CHEAP}` }))
    fireEvent.click(screen.getByRole("button", { name: "Manage models" }))
    fireEvent.click(await screen.findByRole("button", { name: "Default Models" }))
    const vision = screen.getByLabelText("Vision / OCR model")
    expect(vision).toHaveTextContent(CHEAP)
    fireEvent.click(vision)
    fireEvent.click(await screen.findByRole("option", { name: opus }))
    expect(previewApi.pickPreviewModel).toHaveBeenCalledWith(opus)
    await waitFor(() => expect(screen.getByLabelText("Vision / OCR model")).toHaveTextContent(opus))
  })

  it("asks nothing outside a preview", () => {
    vi.stubEnv("NEXT_PUBLIC_BASE_PATH", "")
    show("litellm_proxy/anthropic/claude-opus-5")
    expect(screen.getByRole("button", { name: "Model: anthropic/claude-opus-5" })).toBeInTheDocument()
    expect(previewApi.fetchPreviewModels).not.toHaveBeenCalled()
  })
})
