import { describe, it, expect, vi, beforeEach } from "vitest"
import { fireEvent, render, waitFor, within } from "@testing-library/react"
import type { ModelsResponse } from "@/lib/domain/types"
import type { FactoryActions, FactoryRepoSettings, FactoryRoles, FactoryStoredSettings, FactoryTierModels } from "@/lib/domain/factory"

const core = vi.hoisted(() => ({
  getSettings: vi.fn<(repo: string) => Promise<FactoryRepoSettings>>(),
  setSettings: vi.fn<(repo: string, settings: FactoryStoredSettings) => Promise<unknown>>(),
  getModels: vi.fn<() => Promise<string[]>>(),
  setModels: vi.fn<(models: string[]) => Promise<string[]>>(),
  calls: [] as string[],
}))
const api = vi.hoisted(() => ({
  callFactory: vi.fn(async (action: string, params: Record<string, unknown>) => {
    const repo = params.repo as string
    core.calls.push(action)
    if (action === "models.get") return { models: await core.getModels() }
    if (action === "models.set") return { models: await core.setModels(params.models as string[]) }
    if (action === "settings.get") return core.getSettings(repo)
    if (action === "settings.set") return core.setSettings(repo, params.settings as FactoryStoredSettings)
    throw new Error(`unexpected ${action}`)
  }),
  fetchModels: vi.fn<() => Promise<ModelsResponse>>(),
  getFactoryActions: vi.fn<() => Promise<FactoryActions>>(),
}))

/** The part of the core's `ACTIONS` the dialog reads: the keys `settings.set` declares and the bounds of `maxRounds`. */
const ACTIONS: FactoryActions = {
  actions: {
    "settings.set": {
      summary: "Replace the repository's stored settings",
      params: {
        type: "object",
        required: ["repo", "settings"],
        properties: {
          settings: {
            type: "object",
            properties: { maxRounds: { type: "integer", minimum: 1, maximum: 12 }, preview: { type: "boolean" }, fixMinors: { type: "boolean" }, models: { type: "object" }, roles: { type: "object" } },
          },
        },
      },
      mutates: true,
      hostOnly: false,
    },
  },
}

vi.mock("@/lib/backend/api", () => api)

import { FactorySettingsDialog } from "@/features/factory/FactorySettingsDialog"

const REPO = "/home/me/git/gigachad-bot"

const STORED_WITHOUT_MODELS: FactoryStoredSettings = { maxRounds: 3, preview: true }
const STORED: FactoryStoredSettings = { ...STORED_WITHOUT_MODELS, models: { big: "old-model" } }

const DEFAULT_MODELS: FactoryTierModels = { mini: "anthropic/claude-haiku-5-5", small: "anthropic/claude-sonnet-5-5", big: "anthropic/claude-opus-5-5", huge: "anthropic/claude-fable-5-2" }
const DEFAULT_ROLES: FactoryRoles = { coder: ["small", "big"], reviewer: "big", orchestrator: "huge", scout: "small", architect: "small" }

function settings(stored: FactoryStoredSettings): FactoryRepoSettings {
  return {
    stored,
    resolved: {
      maxRounds: 2, preview: false, ...stored,
      models: { ...DEFAULT_MODELS, ...stored.models },
      roles: { ...DEFAULT_ROLES, ...stored.roles },
    },
    defaults: { maxRounds: 2, preview: false, models: DEFAULT_MODELS, roles: DEFAULT_ROLES },
  }
}

const CATALOG: ModelsResponse = {
  ollama: ["local-model"],
  providers: [
    { label: "Pi", provider_id: "litellm_proxy", source: "pi", models: ["openai-codex/fast", "openrouter/vendor/model"] },
    { label: "OpenRouter", provider_id: "openrouter", models: ["hand-added", "gone"] },
    { label: "Gemini", provider_id: "gemini", models: ["gemini-pro"] },
  ],
  defaults: { default_model: "", small_model: "", vision_model: "", sandbox_model: "" },
  tab_order: [],
  unavailable: ["openrouter/gone"],
}

/** The factory models list as the core holds it. */
const MODELS = ["openai-codex/fast", "openrouter/vendor/model"]

beforeEach(() => {
  core.calls = []
  core.getModels.mockReset().mockResolvedValue(MODELS)
  core.setModels.mockReset().mockImplementation(async (models) => models)
  core.getSettings.mockReset().mockResolvedValue(settings(STORED))
  api.fetchModels.mockReset().mockResolvedValue(CATALOG)
  api.getFactoryActions.mockReset().mockResolvedValue(ACTIONS)
  core.setSettings.mockReset().mockImplementation(async (_repo, saved) => settings(saved))
})

describe("FactorySettingsDialog", () => {
  it("saves the repo's edited settings and models by path, dropping empty model selectors", async () => {
    const onClose = vi.fn()
    const view = render(<FactorySettingsDialog repo={REPO} open onClose={onClose} />)
    const rounds = await view.findByLabelText("Max rounds")
    expect(core.getSettings).toHaveBeenCalledWith(REPO)

    fireEvent.change(rounds, { target: { value: "5" } })
    fireEvent.click(view.getByLabelText("Small model"))
    fireEvent.click(await view.findByRole("option", { name: "openai-codex/fast" }))
    fireEvent.click(view.getByRole("switch", { name: "Preview" }))
    fireEvent.click(view.getByLabelText("Big model"))
    fireEvent.click(view.getByRole("option", { name: "Default (anthropic/claude-opus-5-5)" }))
    fireEvent.click(view.getByRole("button", { name: "Save" }))

    await waitFor(() => expect(onClose).toHaveBeenCalled())
    expect(core.setSettings).toHaveBeenCalledWith(REPO, { maxRounds: 5, preview: false, models: { small: "openai-codex/fast" } })
  })

  it("edits none of the old engine's per-role model and markdown fields: no sandbox, timeouts or agent markdown", async () => {
    const view = render(<FactorySettingsDialog repo={REPO} open onClose={vi.fn()} />)
    await view.findByLabelText("Max rounds")

    for (const label of ["Sandbox", "Model of scout", "Model of architect", "Markdown of coder"]) expect(view.queryByLabelText(label)).toBeNull()
    expect(view.queryByRole("tab")).toBeNull()
    expect(view.getAllByRole("spinbutton")).toHaveLength(1)
  })

  it("does not save a round count outside the bounds the core declares", async () => {
    const view = render(<FactorySettingsDialog repo={REPO} open onClose={vi.fn()} />)
    const rounds = await view.findByLabelText("Max rounds")
    await waitFor(() => expect(rounds).toHaveAttribute("max", "12"))
    expect(rounds).toHaveAttribute("min", "1")
    const save = view.getByRole("button", { name: "Save" })

    for (const value of ["", "0", "13", "2.5"]) {
      fireEvent.change(rounds, { target: { value } })
      expect(save).toBeDisabled()
    }
    fireEvent.change(rounds, { target: { value: "12" } })
    expect(save).toBeEnabled()
  })

  it("leaves a setting the file does not hold unset unless the user changes it, so it follows the defaults", async () => {
    core.getSettings.mockResolvedValue(settings({}))
    const onClose = vi.fn()
    const view = render(<FactorySettingsDialog repo={REPO} open onClose={onClose} />)
    await view.findByLabelText("Max rounds")

    fireEvent.click(view.getByRole("switch", { name: "Preview" }))
    fireEvent.click(view.getByRole("button", { name: "Save" }))

    await waitFor(() => expect(onClose).toHaveBeenCalled())
    expect(core.setSettings).toHaveBeenCalledWith(REPO, { preview: true })
  })

  it("shows the core's refusal inline and stays open", async () => {
    core.setSettings.mockRejectedValueOnce(new Error("settings.maxRounds must be at most 20"))
    const onClose = vi.fn()
    const view = render(<FactorySettingsDialog repo={REPO} open onClose={onClose} />)
    await view.findByLabelText("Max rounds")

    fireEvent.click(view.getByRole("button", { name: "Save" }))

    expect(await view.findByRole("alert")).toHaveTextContent("settings.maxRounds must be at most 20")
    expect(onClose).not.toHaveBeenCalled()
  })

  it("shows a select per tier model and per role in place of the coder and reviewer pickers", async () => {
    core.getSettings.mockResolvedValue(settings({ roles: { orchestrator: "big" } }))
    const view = render(<FactorySettingsDialog repo={REPO} open onClose={vi.fn()} />)
    await view.findByLabelText("Big model")
    expect(view.getByLabelText("Orchestrator")).toHaveTextContent("big")
    expect(view.getByLabelText("Architect")).toHaveTextContent("Default (small)")
    expect(view.queryByLabelText("Advisor")).toBeNull()
    for (const label of ["Mini model", "Small model", "Big model", "Huge model", "Coder tiers", "Reviewer", "Orchestrator", "Scout", "Architect"]) expect(view.getByLabelText(label)).toBeInTheDocument()
    for (const label of ["Model of coder", "Model of reviewer"]) expect(view.queryByLabelText(label)).toBeNull()
  })

  it("saves untouched tier models and roles as they were, writing no default", async () => {
    core.getSettings.mockResolvedValue(settings({ models: { big: "openai-codex/fast" }, roles: { scout: "big" }, maxRounds: 3 }))
    const onClose = vi.fn()
    const view = render(<FactorySettingsDialog repo={REPO} open onClose={onClose} />)
    fireEvent.change(await view.findByLabelText("Max rounds"), { target: { value: "5" } })
    fireEvent.click(view.getByRole("button", { name: "Save" }))
    await waitFor(() => expect(onClose).toHaveBeenCalled())
    expect(core.setSettings).toHaveBeenCalledWith(REPO, { models: { big: "openai-codex/fast" }, roles: { scout: "big" }, maxRounds: 5 })
  })

  it("offers every coder tier list, shows a stored one by its members and last tier, and saves the pick", async () => {
    core.getSettings.mockResolvedValue(settings({ roles: { coder: ["huge", "small", "big"] } }))
    const onClose = vi.fn()
    const view = render(<FactorySettingsDialog repo={REPO} open onClose={onClose} />)
    const coder = await view.findByLabelText("Coder tiers")
    expect(coder).toHaveTextContent("small, huge, big")
    fireEvent.click(coder)
    expect(view.getAllByRole("option").map((option) => option.textContent)).toEqual([
      "Default (small, big)", "mini", "small", "big", "huge",
      "small, mini", "mini, small", "big, mini", "mini, big", "huge, mini", "mini, huge",
      "big, small", "small, big", "huge, small", "small, huge", "huge, big", "big, huge",
      "small, big, mini", "mini, big, small", "mini, small, big", "small, huge, mini", "mini, huge, small", "mini, small, huge",
      "big, huge, mini", "mini, huge, big", "mini, big, huge", "big, huge, small", "small, huge, big", "small, big, huge",
      "small, big, huge, mini", "mini, big, huge, small", "mini, small, huge, big", "mini, small, big, huge",
    ])
    fireEvent.click(view.getByRole("option", { name: "big" }))
    fireEvent.click(view.getByRole("button", { name: "Save" }))
    await waitFor(() => expect(onClose).toHaveBeenCalled())
    expect(core.setSettings.mock.calls[0][1].roles?.coder).toEqual(["big"])

    view.unmount()
    core.getSettings.mockResolvedValue(settings({ roles: { coder: [] } }))
    const next = render(<FactorySettingsDialog repo={REPO} open onClose={vi.fn()} />)
    expect(await next.findByLabelText("Coder tiers")).toHaveTextContent("Default (small, big)")
  })

  it("offers a role's default and the factory's tiers", async () => {
    const view = render(<FactorySettingsDialog repo={REPO} open onClose={vi.fn()} />)
    fireEvent.click(await view.findByLabelText("Reviewer"))
    expect(view.getAllByRole("option").map((option) => option.textContent)).toEqual(["Default (big)", "mini", "small", "big", "huge"])
  })

  it("saves a picked architect tier beside the stored orchestrator and fixMinors, without an advisor key", async () => {
    core.getSettings.mockResolvedValue(settings({ roles: { orchestrator: "big" }, fixMinors: true }))
    const onClose = vi.fn()
    const view = render(<FactorySettingsDialog repo={REPO} open onClose={onClose} />)
    fireEvent.click(await view.findByLabelText("Architect"))
    fireEvent.click(view.getByRole("option", { name: "huge" }))
    fireEvent.click(view.getByRole("button", { name: "Save" }))
    await waitFor(() => expect(onClose).toHaveBeenCalled())
    expect(core.setSettings).toHaveBeenCalledWith(REPO, { roles: { orchestrator: "big", architect: "huge" }, fixMinors: true })
  })

  it("keeps a stored setting the dialog does not show, fixMinors, on save", async () => {
    core.getSettings.mockResolvedValue(settings({ ...STORED, fixMinors: true }))
    const view = render(<FactorySettingsDialog repo={REPO} open onClose={vi.fn()} />)
    fireEvent.change(await view.findByLabelText("Max rounds"), { target: { value: "5" } })
    fireEvent.click(view.getByRole("button", { name: "Save" }))
    await waitFor(() => expect(core.setSettings).toHaveBeenCalled())
    expect(core.setSettings.mock.calls[0][1]).toMatchObject({ fixMinors: true, maxRounds: 5 })
  })

  it("reads the sizes from small and big", async () => {
    core.getSettings.mockResolvedValue(settings({ models: { small: "openai-codex/fast", big: "openrouter/vendor/model", reviewer: "other" } as FactoryStoredSettings["models"] }))
    const view = render(<FactorySettingsDialog repo={REPO} open onClose={vi.fn()} />)
    await waitFor(() => expect(view.getByLabelText("Big model")).toHaveTextContent("openrouter/vendor/model"))
    expect(view.getByLabelText("Small model")).toHaveTextContent("openai-codex/fast")
  })

  it("sends a stored setting the dialog does not show, fixMinors, back on save", async () => {
    core.getSettings.mockResolvedValue(settings({ ...STORED, fixMinors: true }))
    const onClose = vi.fn()
    const view = render(<FactorySettingsDialog repo={REPO} open onClose={onClose} />)
    await view.findByLabelText("Max rounds")
    fireEvent.click(view.getByRole("switch", { name: "Preview" }))
    fireEvent.click(view.getByRole("button", { name: "Save" }))
    await waitFor(() => expect(onClose).toHaveBeenCalled())
    expect(core.setSettings).toHaveBeenCalledWith(REPO, expect.objectContaining({ fixMinors: true, preview: false }))
  })

  it("saves models as {small, big}", async () => {
    const onClose = vi.fn()
    const view = render(<FactorySettingsDialog repo={REPO} open onClose={onClose} />)
    fireEvent.click(await view.findByLabelText("Small model"))
    fireEvent.click(await view.findByRole("option", { name: "openai-codex/fast" }))
    fireEvent.click(view.getByLabelText("Big model"))
    fireEvent.click(view.getByRole("option", { name: "openrouter/vendor/model" }))
    fireEvent.click(view.getByRole("button", { name: "Save" }))
    await waitFor(() => expect(onClose).toHaveBeenCalled())
    expect(core.setSettings).toHaveBeenCalledWith(REPO, {
      ...STORED,
      models: { small: "openai-codex/fast", big: "openrouter/vendor/model" },
    })
  })

  it("leaves out the keys of an empty picker", async () => {
    core.getSettings.mockResolvedValue(settings({ models: { small: "openai-codex/fast", big: "openrouter/vendor/model" } }))
    const onClose = vi.fn()
    const view = render(<FactorySettingsDialog repo={REPO} open onClose={onClose} />)
    await waitFor(() => expect(view.getByLabelText("Small model")).toHaveTextContent("openai-codex/fast"))
    fireEvent.click(view.getByLabelText("Small model"))
    fireEvent.click(view.getByRole("option", { name: "Default (anthropic/claude-sonnet-5-5)" }))
    fireEvent.click(view.getByRole("button", { name: "Save" }))
    await waitFor(() => expect(onClose).toHaveBeenCalled())
    expect(core.setSettings).toHaveBeenLastCalledWith(REPO, { models: { big: "openrouter/vendor/model" } })

    core.getSettings.mockResolvedValue(settings({ models: { big: "openrouter/vendor/model" } }))
    view.unmount()
    const next = render(<FactorySettingsDialog repo={REPO} open onClose={onClose} />)
    await waitFor(() => expect(next.getByLabelText("Big model")).toHaveTextContent("openrouter/vendor/model"))
    fireEvent.click(next.getByLabelText("Big model"))
    fireEvent.click(next.getByRole("option", { name: "Default (anthropic/claude-opus-5-5)" }))
    fireEvent.click(next.getByRole("button", { name: "Save" }))
    await waitFor(() => expect(core.setSettings).toHaveBeenCalledTimes(2))
    expect(core.setSettings).toHaveBeenLastCalledWith(REPO, {})
  })

  it("offers exactly the factory models list per picker, a saved model not on it marked", async () => {
    const view = render(<FactorySettingsDialog repo={REPO} open onClose={vi.fn()} />)
    fireEvent.click(await view.findByLabelText("Big model"))
    await waitFor(() => expect(view.getAllByRole("option").map((option) => option.textContent)).toEqual([
      "Default (anthropic/claude-opus-5-5)", "openai-codex/fast", "openrouter/vendor/model", "old-model (not in the list)",
    ]))
    expect(view.getByRole("option", { name: "old-model (not in the list)" })).toHaveAttribute("aria-selected", "true")
    fireEvent.click(view.getByRole("option", { name: "openrouter/vendor/model" }))
    fireEvent.click(view.getByRole("button", { name: "Save" }))
    await waitFor(() => expect(core.setSettings).toHaveBeenCalledWith(REPO, { ...STORED, models: { big: "openrouter/vendor/model" } }))
    expect(core.setModels).not.toHaveBeenCalled()
  })

  it("edits the factory models list: removes one, adds one gigachad knows, and saves it before the settings", async () => {
    const onClose = vi.fn()
    const view = render(<FactorySettingsDialog repo={REPO} open onClose={onClose} />)
    const list = await view.findByRole("list", { name: "Factory models" })
    expect(within(list).getAllByRole("listitem").map((item) => item.textContent)).toEqual(MODELS)

    fireEvent.click(view.getByRole("button", { name: "Remove openai-codex/fast" }))
    fireEvent.click(view.getByLabelText("Add model"))
    // The served models of the chat selector as gateway ids, without those already listed or unavailable.
    await waitFor(() => expect(view.getAllByRole("option").map((option) => option.textContent)).toEqual([
      "Add model", "google/gemini-pro", "local-model", "openai-codex/fast", "openrouter/hand-added",
    ]))
    fireEvent.click(view.getByRole("option", { name: "google/gemini-pro" }))
    expect(within(list).getAllByRole("listitem").map((item) => item.textContent)).toEqual(["openrouter/vendor/model", "google/gemini-pro"])

    fireEvent.click(view.getByLabelText("Small model"))
    expect(view.getAllByRole("option").map((option) => option.textContent)).toEqual(["Default (anthropic/claude-sonnet-5-5)", "openrouter/vendor/model", "google/gemini-pro"])
    fireEvent.click(view.getByRole("option", { name: "google/gemini-pro" }))
    fireEvent.click(view.getByRole("button", { name: "Save" }))

    await waitFor(() => expect(onClose).toHaveBeenCalled())
    expect(core.setModels).toHaveBeenCalledWith(["openrouter/vendor/model", "google/gemini-pro"])
    expect(core.calls.indexOf("models.set")).toBeLessThan(core.calls.indexOf("settings.set"))
    expect(core.setSettings).toHaveBeenCalledWith(REPO, { ...STORED, models: { small: "google/gemini-pro", big: "old-model" } })
  })

  it("keeps saved selections when loading the factory models fails and permits clearing them", async () => {
    core.getModels.mockRejectedValue(new Error("Could not load the factory models"))
    const view = render(<FactorySettingsDialog repo={REPO} open onClose={vi.fn()} />)
    expect(await view.findByRole("alert")).toHaveTextContent("Could not load the factory models")
    expect(view.queryByLabelText("Add model")).toBeNull()
    fireEvent.click(view.getByLabelText("Big model"))
    expect(view.getByRole("option", { name: "old-model (not in the list)" })).toHaveAttribute("aria-selected", "true")
    fireEvent.click(view.getByRole("option", { name: "Default (anthropic/claude-opus-5-5)" }))
    fireEvent.click(view.getByRole("button", { name: "Save" }))
    await waitFor(() => expect(core.setSettings).toHaveBeenCalledWith(REPO, STORED_WITHOUT_MODELS))
    expect(core.setModels).not.toHaveBeenCalled()
  })

  it("offers no branch and drops a legacy stored one on save", async () => {
    const storedWithBranch = { ...STORED, branch: "develop" } as FactoryStoredSettings
    core.getSettings.mockResolvedValue(settings(storedWithBranch))
    const view = render(<FactorySettingsDialog repo={REPO} open onClose={vi.fn()} />)
    fireEvent.click(await view.findByRole("button", { name: "Save" }))
    await waitFor(() => expect(core.setSettings).toHaveBeenCalledTimes(1))
    expect(view.queryByLabelText("Branch")).toBeNull()
    expect(core.setSettings.mock.calls[0][1]).not.toHaveProperty("branch")
  })

  it("sends a declared untouched stored setting back unchanged and drops an undeclared one", async () => {
    core.getSettings.mockResolvedValue(settings({ ...STORED, fixMinors: true, otherScope: "x" } as FactoryStoredSettings))
    const onClose = vi.fn()
    const view = render(<FactorySettingsDialog repo={REPO} open onClose={onClose} />)
    const save = await view.findByRole("button", { name: "Save" })
    await waitFor(() => expect(save).toBeEnabled())
    fireEvent.click(save)
    await waitFor(() => expect(onClose).toHaveBeenCalled())
    expect(core.setSettings).toHaveBeenCalledWith(REPO, { ...STORED, fixMinors: true })
  })

  it("keeps Save disabled until the actions are loaded and shows their load failure", async () => {
    let failActions: (cause: Error) => void = () => {}
    api.getFactoryActions.mockReturnValue(new Promise((_, reject) => { failActions = reject }))
    const view = render(<FactorySettingsDialog repo={REPO} open onClose={vi.fn()} />)
    await view.findByLabelText("Max rounds")
    expect(view.getByRole("button", { name: "Save" })).toBeDisabled()

    failActions(new Error("factory unreachable"))
    expect(await view.findByRole("alert")).toHaveTextContent("factory unreachable")
    expect(view.getByRole("button", { name: "Save" })).toBeDisabled()
    expect(core.setSettings).not.toHaveBeenCalled()
  })
})
