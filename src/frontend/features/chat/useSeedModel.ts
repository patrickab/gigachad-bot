// The model a tab's chat starts with: the user's most recently used one (`last_model`). Never hardcode a fallback name here.
// - One the catalog does not serve leaves the chat without a model, so the user picks one instead of getting a failed answer
// - A tab's own model that is gone counts as none: the tab may have kept it from an earlier visit
// - An Ollama that does not answer lists no models: a tab's local model then stays, so its chat never moves to a cloud model
import { useEffect } from "react"
import { useTab } from "@/contexts/TabContext"
import type { ModelsResponse } from "@/lib/domain/types"
import { gatewayModelId, servedModel } from "@/lib/models"
import { useUserSetting } from "@/lib/settings/userSettings"

/** Whether `model` is a local one while the catalog lists none at all: Ollama may just be down. */
function isUnreachable(catalog: ModelsResponse | null, model: string): boolean {
  return catalog?.ollama.length === 0 && gatewayModelId(model).startsWith("ollama/")
}

/** Seed the enclosing tab's blank or gone model; `catalog` is null while it loads. A served model picked in the tab stays. */
export function useSeedModel(catalog: ModelsResponse | null): void {
  const { tab: { config: { selectedModel } }, updateConfig } = useTab()
  const [lastModel] = useUserSetting("last_model")
  useEffect(() => {
    if (isUnreachable(catalog, selectedModel)) return
    const seed = servedModel(catalog, lastModel) ?? ""
    // A new tab may start with the last model before the catalog is known (`SettingsProvider`)
    const isSeeded = !servedModel(catalog, selectedModel) || selectedModel === lastModel
    if (isSeeded && selectedModel !== seed) updateConfig({ selectedModel: seed })
  }, [selectedModel, lastModel, catalog, updateConfig])
}
