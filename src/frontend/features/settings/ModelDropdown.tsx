// The model picker of chats, agent threads and documents: the pick list per provider, and Manage models behind it.
// - Its name collapses to the icon only inside a conversation's top bar, which measures the room (`useTopBarFit`)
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

/** An agent thread's harness and the harnesses it may switch to. */
export interface HarnessChoice {
  harness: string
  harnesses: { id: string; label: string }[]
  onHarness: (harnessId: string) => void
}

interface ModelDropdownProps {
  /** The full catalog: Manage models edits and saves this, never a narrowed copy. */
  models: ModelsResponse | null
  /** Narrows the pick list (a tab's own models); defaults and Manage models still see the full `models`. */
  pickModels?: (models: ModelsResponse) => ModelsResponse
  loadError?: string | null
  selectedModel: string
  onSelect: (model: string) => void
  onProvidersChange: (providers: ModelProvider[]) => Promise<void>
  onTabOrderChange?: (order: string[]) => Promise<void>
  onDefaultsChange: (defaults: ModelDefaults) => Promise<void>
  /** Side of the trigger the panel opens on. */
  placement?: "above" | "below"
  /** Replaces Manage models' provider admin (a proprietary harness's own model list); `back` returns to the pick list. */
  settingsView?: (back: () => void) => ReactNode
  /** The harness whose models the list shows, switchable at the top of Manage models where more than one is offered. */
  harnessChoice?: HarnessChoice
}

/** Bare model name for the compact trigger: `litellm_proxy/anthropic/claude-sonnet-5` -> `claude-sonnet-5`. */
function shortName(model: string): string {
  return model.slice(model.lastIndexOf("/") + 1)
}

/** Row text: a Pi pick drops its provider segment, the tab already names it. */
function rowName(model: string): string {
  const name = displayName(model)
  return model.startsWith(`${PI_LITELLM_ID}/`) ? name.slice(name.indexOf("/") + 1) : name
}

export function ModelDropdown({ models, pickModels, loadError, selectedModel: storedModel, onSelect, onProvidersChange, onTabOrderChange, onDefaultsChange, placement = "above", settingsView, harnessChoice }: ModelDropdownProps) {
  // The name collapses where a conversation's top bar would cover it, without a bar it stays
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

  return <div data-compact={compact} className="group/model min-w-0">
    <PopoverSelector
    triggerLabel={`Model: ${fullLabel}`}
    triggerClassName="h-8.5 gap-0 px-[11px]"
    triggerContent={<>
      <Cpu className="h-3 w-3 shrink-0" />
      <span data-extra-outer className="block max-w-[146px] overflow-hidden opacity-100 transition-[max-width,opacity] ease-[cubic-bezier(0.22,1,0.36,1)] motion-reduce:transition-none group-[[data-compact=true]:not(:hover):not(:focus-within)]/model:max-w-0 group-[[data-compact=true]:not(:hover):not(:focus-within)]/model:opacity-0">
        <span data-extra-inner className="block w-max pl-1.5">
          <span className="block max-w-[140px] truncate">{selectedModel ? shortName(selectedModel) : fullLabel}</span>
        </span>
      </span>
    </>}
    label="Model"
    categories={pickGroups.map((group) => ({ key: group.label, label: group.label, items: group.models }))}
    itemKey={(model) => model}
    isSelected={(model) => model === selectedModel}
    renderItem={(model) => <span className="flex-1 truncate">{rowName(model)}</span>}
    onSelect={(model) => {
      // A catalog pick becomes the user's most recently used model; a proprietary harness's own model ids are no selectors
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
    placement={placement}
    panelClassName={settings.configuring ? "w-max min-w-72" : undefined}
    onClose={settings.close}
    />
  </div>
}
