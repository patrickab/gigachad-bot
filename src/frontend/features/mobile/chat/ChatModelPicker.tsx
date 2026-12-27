// The phone's model picker of a chat: the groups of `modelGroups` (`@/lib/models`) in the model sheet.
"use client"

import type { ModelsResponse } from "@/lib/domain/types"
import { usePreviewModels } from "@/hooks/usePreviewModels"
import { displayName, modelGroups, selectorIdOf } from "@/lib/models"
import { ModelSheet, type ModelGroup } from "../ModelSheet"

function sheetGroups(catalog: ModelsResponse): ModelGroup[] {
  return modelGroups(catalog).map(({ label, models }) => ({ label, models: models.map((model) => ({ value: model, label: displayName(model) })) }))
}

/** `catalog` is undefined while it loads. */
export function ChatModelPicker({ catalog, current, onChange }: {
  catalog: ModelsResponse | undefined
  current: string | null
  onChange: (model: string) => void
}) {
  const preview = usePreviewModels()
  const running = current ? preview.runs(current) : current
  const shown = catalog && running && running !== current ? selectorIdOf(catalog, running) : current
  return <ModelSheet groups={catalog ? sheetGroups(catalog) : []} value={shown ?? ""} label={shown ? displayName(shown) : "Pick a model"} disabled={!catalog}
    onChange={(model) => preview.pick(model, () => onChange(model))} />
}
