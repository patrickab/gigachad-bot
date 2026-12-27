import { renderHook } from "@testing-library/react"
import { useState, type ReactNode } from "react"
import { beforeEach, expect, it, vi } from "vitest"
import { DEFAULT_TAB_CONFIG, type TabConfig } from "@/contexts/SettingsContext"
import { TabContext, useTab, type TabContextValue } from "@/contexts/TabContext"
import type { ModelsResponse } from "@/lib/domain/types"
import { resetUserSettings } from "@/lib/settings/userSettings"
import { useSeedModel } from "../useSeedModel"

vi.mock("@/lib/client/api", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/lib/client/api")>(),
  fetchUserSettings: vi.fn(async () => ({})),
}))

const catalog: ModelsResponse = {
  ollama: [], unavailable: [], tab_order: [], defaults: { small_model: "openai/gpt", vision_model: "openai/gpt" },
  providers: [{ label: "OpenAI", provider_id: "openai", models: ["gpt"] }],
}

function renderSeed(lastModel: string, selectedModel: string) {
  resetUserSettings()
  localStorage.setItem("user-settings", JSON.stringify({ last_model: lastModel }))
  function Tab({ children }: { children: ReactNode }) {
    const [config, setConfig] = useState<TabConfig>({ ...DEFAULT_TAB_CONFIG, selectedModel })
    const [updateConfig] = useState(() => (update: Partial<TabConfig>) => setConfig((current) => ({ ...current, ...update })))
    return <TabContext.Provider value={{ tab: { config }, updateConfig } as TabContextValue}>{children}</TabContext.Provider>
  }
  return renderHook(({ models }) => {
    useSeedModel(models)
    return useTab().tab.config.selectedModel
  }, { wrapper: Tab, initialProps: { models: null as ModelsResponse | null } })
}

beforeEach(() => {
  const stored = new Map<string, string>()
  vi.stubGlobal("localStorage", { getItem: (key: string) => stored.get(key) ?? null, setItem: (key: string, value: string) => { stored.set(key, value) } })
})

it.each([
  { lastModel: "openai/gpt", selected: "", loading: "openai/gpt", loaded: "openai/gpt" },
  { lastModel: "m", selected: "", loading: "m", loaded: "" },
  { lastModel: "m", selected: "m", loading: "m", loaded: "" },
  { lastModel: "openai/gpt", selected: "m", loading: "m", loaded: "openai/gpt" },
  { lastModel: "m", selected: "openai/gpt", loading: "openai/gpt", loaded: "openai/gpt" },
])("last model $lastModel, tab's model '$selected': '$loaded' once the catalog is known", ({ lastModel, selected, loading, loaded }) => {
  const { result, rerender } = renderSeed(lastModel, selected)
  expect(result.current).toBe(loading)

  rerender({ models: catalog })

  expect(result.current).toBe(loaded)
})

it("keeps a tab's local model while Ollama lists none, and drops one that Ollama no longer has", () => {
  const { result, rerender } = renderSeed("openai/gpt", "ollama/gemma4")

  rerender({ models: catalog })
  expect(result.current).toBe("ollama/gemma4")

  rerender({ models: { ...catalog, ollama: ["ollama/other"] } })
  expect(result.current).toBe("openai/gpt")
})
