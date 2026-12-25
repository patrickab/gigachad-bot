// The phone's model picker of an agent thread: the harness catalog's models in the model sheet, grouped by harness.
// - Only available harnesses with models are offered; a current model the catalog does not list still shows, unpickable
// - A pick keeps the thinking level where the new model offers it (`modelRefFor`, shared with the desktop)
"use client"

import { useHarnessCatalog } from "@/features/threads/threadLists"
import type { ModelRef } from "@/lib/client"
import { modelRefFor, selectableHarnesses } from "@/lib/domain/threads"
import { ModelSheet } from "../ModelSheet"

function optionValue(harnessId: string, modelId: string): string {
  return JSON.stringify([harnessId, modelId])
}

export function ThreadModelPicker({ current, onChange }: { current: ModelRef | null; onChange: (model: ModelRef) => void }) {
  const { harnesses } = useHarnessCatalog()
  const selectable = selectableHarnesses(harnesses)
  const listed = selectable.find((harness) => harness.id === current?.harness)?.models.find((model) => model.id === current?.model)

  const pick = (value: string) => {
    const [harnessId, modelId] = JSON.parse(value) as [string, string]
    const harness = selectable.find((candidate) => candidate.id === harnessId)
    const model = harness?.models.find((candidate) => candidate.id === modelId)
    if (harness && model) onChange(modelRefFor(harness, model, current?.thinking ?? null))
  }

  return (
    <ModelSheet
      groups={selectable.map((harness) => ({ label: harness.label, models: harness.models.map((model) => ({ value: optionValue(harness.id, model.id), label: model.label })) }))}
      value={current ? optionValue(current.harness, current.model) : ""}
      label={listed?.label ?? current?.model ?? "Model"}
      disabled={!current}
      onChange={pick}
      thinking={current?.thinking && listed && listed.thinkingLevels.length > 1
        ? { levels: listed.thinkingLevels, value: current.thinking, onChange: (level) => onChange({ ...current, thinking: level as ModelRef["thinking"] }) }
        : undefined}
    />
  )
}
