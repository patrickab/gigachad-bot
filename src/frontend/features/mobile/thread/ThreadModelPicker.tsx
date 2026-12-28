// The phone's model picker of an agent thread: the available models grouped by harness. A pick keeps the thinking level
// where the new model offers it.
"use client"

import { usePreviewModels } from "@/hooks/usePreviewModels"
import { useHarnessCatalog } from "@/features/threads/threadLists"
import type { ModelRef } from "@/lib/client"
import { modelRefFor, PI_HARNESS, selectableHarnesses } from "@/lib/domain/threads"
import { ModelSheet } from "../ModelSheet"

function optionValue(harnessId: string, modelId: string): string {
  return JSON.stringify([harnessId, modelId])
}

export function ThreadModelPicker({ current: stored, onChange }: { current: ModelRef | null; onChange: (model: ModelRef) => void }) {
  const { harnesses } = useHarnessCatalog()
  const preview = usePreviewModels()
  const current = stored?.harness === PI_HARNESS ? { ...stored, model: preview.runs(stored.model) } : stored
  const selectable = selectableHarnesses(harnesses)
  const listed = selectable.find((harness) => harness.id === current?.harness)?.models.find((model) => model.id === current?.model)

  const pick = (value: string) => {
    const [harnessId, modelId] = JSON.parse(value) as [string, string]
    const harness = selectable.find((candidate) => candidate.id === harnessId)
    const model = harness?.models.find((candidate) => candidate.id === modelId)
    if (!harness || !model) return
    const select = () => onChange(modelRefFor(harness, model, current?.thinking ?? null))
    if (harness.id === PI_HARNESS) preview.pick(model.id, select)
    else select()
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
