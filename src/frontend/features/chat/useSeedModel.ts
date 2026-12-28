// The model a tab's chat starts with: the user's last used one, none when the catalog does not serve it.
// Never fall back to a hardcoded model.
import { useEffect } from "react"
import { useTab } from "@/contexts/TabContext"
import type { ModelsResponse } from "@/lib/domain/types"
import { gatewayModelId, servedModel } from "@/lib/models"
import { useUserSetting } from "@/lib/settings/userSettings"

// Ollama may just be down: the tab's local model stays, so its chat never moves to a cloud model
function isUnreachable(catalog: ModelsResponse | null, model: string): boolean {
  return catalog?.ollama.length === 0 && gatewayModelId(model).startsWith("ollama/")
}

/** Seed the enclosing tab's blank or gone model; `catalog` is null while it loads. */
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
