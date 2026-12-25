// The phone's model picker of a chat: the model catalog in the model sheet, one group per provider in the saved order.
// - Models the gateway does not serve (`unavailable`) are left out; a remembered model that is gone counts as none (`servedModel`)
"use client"

import type { ModelsResponse } from "@/lib/domain/types"
import { displayName, orderProviders, qualifiedModelIds } from "@/lib/models"
import { ModelSheet, type ModelGroup } from "../ModelSheet"

function modelGroups(catalog: ModelsResponse): ModelGroup[] {
  const unavailable = new Set(catalog.unavailable)
  const groups = [
    { label: "Ollama", models: catalog.ollama },
    ...catalog.providers.map((provider) => ({ label: provider.label, models: qualifiedModelIds(provider) })),
  ].map((group) => ({ ...group, models: group.models.filter((model) => !unavailable.has(model)).map((model) => ({ value: model, label: displayName(model) })) }))
  return orderProviders(groups.filter((group) => group.models.length > 0), catalog.tab_order)
}

/** `model` while the catalog loads or when it serves it, else null: a remembered model may be gone. */
export function servedModel(catalog: ModelsResponse | undefined, model: string | null): string | null {
  if (!catalog || !model) return model
  return modelGroups(catalog).some((group) => group.models.some(({ value }) => value === model)) ? model : null
}

/** `catalog` is undefined while it loads. */
export function ChatModelPicker({ catalog, current, onChange }: {
  catalog: ModelsResponse | undefined
  current: string | null
  onChange: (model: string) => void
}) {
  return <ModelSheet groups={catalog ? modelGroups(catalog) : []} value={current ?? ""} label={current ? displayName(current) : "Pick a model"} disabled={!catalog} onChange={onChange} />
}
