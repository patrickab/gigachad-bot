// Tests of the factory's settings dialog with the factory calls stubbed: the repository's settings are shown to read, and Save
// stores only a changed factory models list.
// - The faked core refuses `settings.set`, as the real one does
import { describe, it, expect, vi, beforeEach } from "vitest"
import { fireEvent, render, waitFor, within, type RenderResult } from "@testing-library/react"
import type { ModelsResponse } from "@/lib/domain/types"
import type { FactoryRepoSettings, FactoryResolvedSettings } from "@/lib/domain/factory"

const core = vi.hoisted(() => ({
  getSettings: vi.fn<(repo: string) => Promise<FactoryRepoSettings>>(),
  getModels: vi.fn<() => Promise<string[]>>(),
  setModels: vi.fn<(models: string[]) => Promise<string[]>>(),
}))
const api = vi.hoisted(() => ({
  callFactory: vi.fn(async (action: string, params: Record<string, unknown>) => {
    if (action === "models.get") return { models: await core.getModels() }
    if (action === "models.set") return { models: await core.setModels(params.models as string[]) }
    if (action === "settings.get") return core.getSettings(params.repo as string)
    throw new Error(`refused: ${action}`)
  }),
  fetchModels: vi.fn<() => Promise<ModelsResponse>>(),
}))

vi.mock("@/lib/client/api", () => api)

import { FactorySettingsDialog } from "@/features/factory/FactorySettingsDialog"

const REPO = "/home/me/git/gigachad-bot"

const DEFAULTS: FactoryResolvedSettings = {
  maxRounds: 2,
  preview: false,
  fixMinors: false,
  outputReportTokens: 0,
  outputStopTokens: 0,
  models: { cheap: "mistral/deepseek-v4-1-flash-1017", mini: "anthropic/claude-haiku-5-5", small: "anthropic/claude-sonnet-5-5", big: "anthropic/claude-opus-5-5", huge: "anthropic/claude-fable-5-2" },
  roles: { coder: ["small", "big"], reviewer: "big", orchestrator: "huge", scout: "small", architect: "small", explainer: "big" },
}
const SETTINGS: FactoryRepoSettings = {
  stored: { maxRounds: 3, preview: true, models: { big: "own/big-model" }, roles: { scout: "mini" } },
  resolved: { ...DEFAULTS, maxRounds: 3, preview: true, models: { ...DEFAULTS.models, big: "own/big-model" }, roles: { ...DEFAULTS.roles, scout: "mini" } },
  defaults: DEFAULTS,
  source: { path: "factory.yaml", branch: "master", commit: "0123456789abcdef0123456789abcdef01234567" },
}

const CATALOG: ModelsResponse = {
  ollama: ["local-model"],
  providers: [
    { label: "Pi", provider_id: "litellm_proxy", source: "pi", models: ["openai-codex/fast", "openrouter/vendor/model"] },
    { label: "OpenRouter", provider_id: "openrouter", models: ["hand-added", "gone"] },
    { label: "Gemini", provider_id: "gemini", models: ["gemini-pro"] },
  ],
  defaults: { small_model: "", vision_model: "" },
  tab_order: [],
  unavailable: ["openrouter/gone"],
}

/** The factory models list as the core holds it. */
const MODELS = ["openai-codex/fast", "openrouter/vendor/model"]

beforeEach(() => {
  core.getModels.mockReset().mockResolvedValue(MODELS)
  core.setModels.mockReset().mockImplementation(async (models) => models)
  core.getSettings.mockReset().mockResolvedValue(SETTINGS)
  api.fetchModels.mockReset().mockResolvedValue(CATALOG)
})

function shownSettings(section: HTMLElement): Record<string, string | null> {
  const values = within(section).getAllByRole("definition")
  return Object.fromEntries(within(section).getAllByRole("term").map((term, index) => [term.textContent, values[index].textContent]))
}

function clickSave(view: RenderResult): void {
  fireEvent.click(view.getByRole("button", { name: "Save" }))
}

describe("FactorySettingsDialog", () => {
  it("shows the repository's settings read-only with their source, those it does not set marked as defaults", async () => {
    const onEditConfig = vi.fn()
    const view = render(<FactorySettingsDialog repo={REPO} open onClose={vi.fn()} onEditConfig={onEditConfig} />)
    const section = await view.findByRole("region", { name: "Repository settings" })

    expect(core.getSettings).toHaveBeenCalledWith(REPO)
    expect(shownSettings(section)).toEqual({
      "Cheap model": "mistral/deepseek-v4-1-flash-1017 (default)",
      "Mini model": "anthropic/claude-haiku-5-5 (default)",
      "Small model": "anthropic/claude-sonnet-5-5 (default)",
      "Big model": "own/big-model",
      "Huge model": "anthropic/claude-fable-5-2 (default)",
      "Coder tiers, default last": "small, big (default)",
      Reviewer: "big (default)",
      Orchestrator: "huge (default)",
      Scout: "mini",
      Architect: "small (default)",
      Explainer: "big (default)",
      Preview: "on",
      "Max rounds": "3",
    })
    for (const sourcePart of ["factory.yaml", "master", "0123456"]) expect(section).toHaveTextContent(sourcePart)
    expect(section.querySelector("input, select, textarea")).toBeNull()
    fireEvent.click(within(section).getByRole("button", { name: "Edit" }))
    expect(onEditConfig).toHaveBeenCalledTimes(1)
  })

  it("shows the defaults of a repository without a factory.yaml", async () => {
    core.getSettings.mockResolvedValue({ stored: {}, resolved: DEFAULTS, defaults: DEFAULTS, source: null })
    const view = render(<FactorySettingsDialog repo={REPO} open onClose={vi.fn()} onEditConfig={vi.fn()} />)
    const section = await view.findByRole("region", { name: "Repository settings" })
    expect(shownSettings(section)["Max rounds"]).toBe("2 (default)")
    expect(section).toHaveTextContent("no factory.yaml")
  })

  it("stores a changed factory models list and closes", async () => {
    const onClose = vi.fn()
    const view = render(<FactorySettingsDialog repo={REPO} open onClose={onClose} onEditConfig={vi.fn()} />)
    const list = await view.findByRole("list", { name: "Factory models" })
    expect(within(list).getAllByRole("listitem").map((item) => item.textContent)).toEqual(MODELS)

    fireEvent.click(view.getByRole("button", { name: "Remove openai-codex/fast" }))
    fireEvent.click(view.getByLabelText("Add model"))
    // The served models of the chat selector as gateway ids, without those already listed or unavailable.
    await waitFor(() => expect(view.getAllByRole("option").map((option) => option.textContent)).toEqual([
      "Add model", "google/gemini-pro", "local-model", "openai-codex/fast", "openrouter/hand-added",
    ]))
    fireEvent.click(view.getByRole("option", { name: "google/gemini-pro" }))
    clickSave(view)

    await waitFor(() => expect(onClose).toHaveBeenCalled())
    expect(core.setModels).toHaveBeenCalledWith(["openrouter/vendor/model", "google/gemini-pro"])
  })

  it("closes without storing an unchanged list", async () => {
    const onClose = vi.fn()
    const view = render(<FactorySettingsDialog repo={REPO} open onClose={onClose} onEditConfig={vi.fn()} />)
    await view.findByRole("list", { name: "Factory models" })
    clickSave(view)
    await waitFor(() => expect(onClose).toHaveBeenCalled())
    expect(core.setModels).not.toHaveBeenCalled()
  })

  it("stays open with the error when the list is refused", async () => {
    core.setModels.mockRejectedValue(new Error("models: not a provider/model id"))
    const onClose = vi.fn()
    const view = render(<FactorySettingsDialog repo={REPO} open onClose={onClose} onEditConfig={vi.fn()} />)
    fireEvent.click(await view.findByRole("button", { name: "Remove openai-codex/fast" }))
    clickSave(view)
    expect(await view.findByRole("alert")).toHaveTextContent("models: not a provider/model id")
    expect(onClose).not.toHaveBeenCalled()
  })

  it("never stores a list that failed to load", async () => {
    core.getModels.mockRejectedValue(new Error("factory unreachable"))
    const onClose = vi.fn()
    const view = render(<FactorySettingsDialog repo={REPO} open onClose={onClose} onEditConfig={vi.fn()} />)
    expect(await view.findByRole("alert")).toHaveTextContent("factory unreachable")
    expect(view.queryByLabelText("Add model")).toBeNull()
    clickSave(view)
    await waitFor(() => expect(onClose).toHaveBeenCalled())
    expect(core.setModels).not.toHaveBeenCalled()
  })
})
