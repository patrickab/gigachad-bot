// The model picker of chats, agent threads and documents: the pick list per provider, and Manage models behind it.
"use client"

import { useTopBarFit } from "@/components/ui/top-bar/TopBarFit"
import { Cpu, Settings2 } from "lucide-react"
import type { ReactNode } from "react"
import { displayName, modelGroups, PI_LITELLM_ID, selectorIdOf } from "@/lib/models"
import type { ModelDefaults, ModelProvider, ModelsResponse } from "@/lib/domain/types"
import { errorMessage } from "@/lib/utils"
import { rememberLastModel } from "@/lib/settings/userSettings"
import { PopoverSelector } from "@/components/ui/PopoverSelector"
import { Skeleton } from "@/components/ui/Skeleton"
import { LazyModelSettingsPanel } from "@/features/settings/LazySettings"
import { usePreviewModels } from "@/hooks/usePreviewModels"
import { ModelSettingsError, useModelSettings } from "@/features/settings/useModelSettings"

export interface HarnessChoice {
  harness: string
  harnesses: { id: string; label: string }[]
  onHarness: (harnessId: string) => void
}

interface ModelDropdownProps {
  // Manage models saves this: never pass a narrowed copy
  models: ModelsResponse | null
  /** Narrows the pick list alone. */
  pickModels?: (models: ModelsResponse) => ModelsResponse
  loadError?: string | null
  selectedModel: string
  onSelect: (model: string) => void
  onProvidersChange: (providers: ModelProvider[]) => Promise<void>
  onTabOrderChange?: (order: string[]) => Promise<void>
  onDefaultsChange: (defaults: ModelDefaults) => Promise<void>
  /** Replaces Manage models with a proprietary harness's own model list; `back` returns to the pick list. */
  settingsView?: (back: () => void) => ReactNode
  harnessChoice?: HarnessChoice
}

function bareModelName(model: string): string {
  return model.slice(model.lastIndexOf("/") + 1)
}

// A Pi pick drops its provider segment, the tab already names it
function rowName(model: string): string {
  const name = displayName(model)
  return model.startsWith(`${PI_LITELLM_ID}/`) ? name.slice(name.indexOf("/") + 1) : name
}

export function ModelDropdown({ models, pickModels, loadError, selectedModel: storedModel, onSelect, onProvidersChange, onTabOrderChange, onDefaultsChange, settingsView, harnessChoice }: ModelDropdownProps) {
  const compact = useTopBarFit()?.left ?? false
  const settings = useModelSettings(onProvidersChange, onDefaultsChange)
  const preview = usePreviewModels()

  if (models === null) return loadError
    ? <span className="mx-2 text-xs text-ink-muted">Models unavailable</span>
    : <Skeleton className="mx-2 h-4 w-28" />

  const pickGroups = modelGroups(pickModels ? pickModels(models) : models)
  const choices = modelGroups(models).flatMap((group) => group.models)
  // A proprietary harness's own model (`settingsView`) never reaches a preview's pin
  const isPinned = (model: string) => model !== "" && !settingsView
  const running = isPinned(storedModel) ? preview.runs(storedModel) : storedModel
  const selectedModel = running === storedModel ? storedModel : selectorIdOf(models, running)
  const reorderProviders = (labels: string[]) => void onTabOrderChange?.(labels).catch((reason) => settings.setError(errorMessage(reason, "Could not save provider order")))
  const fullLabel = selectedModel ? displayName(selectedModel) : "Select model"

  return <div data-compact={compact} className="group/model min-w-0 [&_button]:max-w-full">
    <PopoverSelector
    triggerLabel={`Model: ${fullLabel}`}
    triggerClassName="h-8.5 gap-0 px-[11px]"
    triggerContent={<>
      <Cpu className="h-3 w-3 shrink-0" />
      <span data-extra-outer className="-mr-2 block max-w-[154px] overflow-hidden opacity-100 mask-r-from-[calc(100%-0.5rem)] transition-[max-width,opacity] ease-[cubic-bezier(0.22,1,0.36,1)] motion-reduce:transition-none group-[[data-compact=true]:not(:hover):not(:focus-within)]/model:mr-0 group-[[data-compact=true]:not(:hover):not(:focus-within)]/model:max-w-0 group-[[data-compact=true]:not(:hover):not(:focus-within)]/model:opacity-0">
        <span data-extra-inner className="block w-max pl-1.5 pr-2">
          <span className="block max-w-[140px] truncate">{selectedModel ? bareModelName(selectedModel) : fullLabel}</span>
        </span>
      </span>
    </>}
    label="Model"
    categories={pickGroups.map((group) => ({ key: group.label, label: group.label, items: group.models }))}
    itemKey={(model) => model}
    isSelected={(model) => model === selectedModel}
    renderItem={(model) => <span className="flex-1 truncate">{rowName(model)}</span>}
    onSelect={(model) => {
      // A proprietary harness's own model ids are no selectors
      if (choices.includes(model)) rememberLastModel(model)
      if (isPinned(model)) preview.pick(model, () => onSelect(model))
      else onSelect(model)
    }}
    onReorderCategories={reorderProviders}
    switcher={harnessChoice && harnessChoice.harnesses.length > 1 ? { label: "Harness", options: harnessChoice.harnesses, value: harnessChoice.harness, onChange: harnessChoice.onHarness } : undefined}
    headerAction={{ icon: Settings2, label: "Manage models", onClick: () => settings.setConfiguring(true) }}
    footer={settings.error && <ModelSettingsError error={settings.error} />}
    view={settings.configuring ? settingsView ? settingsView(() => settings.setConfiguring(false)) : <LazyModelSettingsPanel settings={settings} models={models} choices={choices} /> : undefined}
    emptyText="No models added yet"
    placement="below"
    panelClassName={settings.configuring ? "w-max min-w-72" : undefined}
    onClose={settings.close}
    />
  </div>
}
