// The phone's model picker of an agent thread: a native select over the harness catalog's models, grouped by harness.
// - Only available harnesses with models are offered; a current model the catalog does not list still shows, unpickable
// - A pick keeps the thinking level where the new model offers it (`modelRefFor`, shared with the desktop)
"use client"

import { useHarnessCatalog } from "@/features/threads/threadLists"
import type { ModelRef } from "@/lib/client"
import { modelRefFor, selectableHarnesses } from "@/lib/domain/threads"

function optionValue(harnessId: string, modelId: string): string {
  return JSON.stringify([harnessId, modelId])
}

export function ThreadModelPicker({ current, onChange }: { current: ModelRef | null; onChange: (model: ModelRef) => void }) {
  const { harnesses } = useHarnessCatalog()
  const selectable = selectableHarnesses(harnesses)
  const currentValue = current ? optionValue(current.harness, current.model) : ""
  const isCurrentListed = selectable.some((harness) => harness.id === current?.harness && harness.models.some((model) => model.id === current?.model))

  const pick = (value: string) => {
    const [harnessId, modelId] = JSON.parse(value) as [string, string]
    const harness = selectable.find((candidate) => candidate.id === harnessId)
    const model = harness?.models.find((candidate) => candidate.id === modelId)
    if (harness && model) onChange(modelRefFor(harness, model, current?.thinking ?? null))
  }

  return (
    <select
      aria-label="Model"
      value={currentValue}
      disabled={!current}
      onChange={(event) => pick(event.target.value)}
      className="min-h-11 min-w-0 max-w-[55%] truncate rounded-md bg-transparent px-2 text-base text-ink-muted active:bg-hover disabled:opacity-40"
    >
      {current && !isCurrentListed && <option value={currentValue} disabled>{current.model}</option>}
      {selectable.map((harness) => (
        <optgroup key={harness.id} label={harness.label}>
          {harness.models.map((model) => <option key={model.id} value={optionValue(harness.id, model.id)}>{model.label}</option>)}
        </optgroup>
      ))}
    </select>
  )
}
