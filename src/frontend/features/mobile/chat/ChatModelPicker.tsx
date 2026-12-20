// The phone's model picker of a chat: a native select over the model catalog, one group per provider in the saved order.
// - Models the gateway does not serve (`unavailable`) are left out; a current model the catalog does not list still shows
"use client"

import type { ModelsResponse } from "@/lib/domain/types"
import { displayName, orderProviders, qualifiedModelIds } from "@/lib/models"

interface ModelGroup { label: string; models: string[] }

function modelGroups(catalog: ModelsResponse): ModelGroup[] {
  const unavailable = new Set(catalog.unavailable)
  const groups = [
    { label: "Ollama", models: catalog.ollama },
    ...catalog.providers.map((provider) => ({ label: provider.label, models: qualifiedModelIds(provider) })),
  ].map((group) => ({ ...group, models: group.models.filter((model) => !unavailable.has(model)) }))
  return orderProviders(groups.filter((group) => group.models.length > 0), catalog.tab_order)
}

/** `catalog` is undefined while it loads. */
export function ChatModelPicker({ catalog, current, onChange }: {
  catalog: ModelsResponse | undefined
  current: string | null
  onChange: (model: string) => void
}) {
  const groups = catalog ? modelGroups(catalog) : []
  const isCurrentListed = groups.some((group) => current !== null && group.models.includes(current))

  return (
    <select
      aria-label="Model"
      value={current ?? ""}
      disabled={!catalog}
      onChange={(event) => onChange(event.target.value)}
      className="min-h-11 min-w-0 max-w-[55%] truncate rounded-md bg-transparent px-2 text-base text-ink-muted active:bg-hover disabled:opacity-40"
    >
      {current && !isCurrentListed && <option value={current} disabled>{displayName(current)}</option>}
      {groups.map((group) => (
        <optgroup key={group.label} label={group.label}>
          {group.models.map((model) => <option key={model} value={model}>{displayName(model)}</option>)}
        </optgroup>
      ))}
    </select>
  )
}
