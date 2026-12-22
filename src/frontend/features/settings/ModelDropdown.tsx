"use client"

import { useTopBarFit } from "@/components/ui/TopBarFit"
import { Cpu, Settings2 } from "lucide-react"
import type { ReactNode } from "react"
import { displayName, orderProviders, PI_LITELLM_ID, PI_MODEL_SOURCE, PI_PROVIDER_LABEL, qualifiedModelIds } from "@/lib/models"
import type { ModelDefaults, ModelProvider, ModelsResponse } from "@/lib/domain/types"
import { errorMessage } from "@/lib/utils"
import { rememberLastModel } from "@/lib/settings/userSettings"
import { PopoverSelector } from "@/components/ui/PopoverSelector"
import { Skeleton } from "@/components/ui/Skeleton"
import { LazyModelSettingsPanel } from "@/features/settings/LazySettings"
import { ModelSettingsError, useModelSettings } from "@/features/settings/useModelSettings"
import { useCompactLabel } from "@/features/settings/useCompactLabel"

/** An agent thread's harness and the harnesses it may switch to. */
export interface HarnessChoice {
  harness: string
  harnesses: { id: string; label: string }[]
  onHarness: (harnessId: string) => void
}

interface ProviderTab { label: string; models: string[] }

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
  /** Collapse the name when the expanded pill would cover this column. */
  chatColumn?: HTMLElement | null
  /** Replaces Manage models' provider admin (a proprietary harness's own model list); `back` returns to the pick list. */
  settingsView?: (back: () => void) => ReactNode
  /** The harness whose models the list shows, switchable at the top of Manage models where more than one is offered. */
  harnessChoice?: HarnessChoice
}

/** Bare model name for the compact trigger: `litellm_proxy/anthropic/claude-sonnet-5` -> `claude-sonnet-5`. */
function shortName(model: string): string {
  return model.slice(model.lastIndexOf("/") + 1)
}

const byDisplayName = (a: string, b: string) => displayName(a).localeCompare(displayName(b))

/** Pi picks (`litellm_proxy/<pi-provider>/<id>`) grouped into one tab per Pi provider: `Anthropic`, `Mistral`. */
function piProviderTabs(ids: string[]): ProviderTab[] {
  const tabs = new Map<string, string[]>()
  for (const id of ids) {
    const name = displayName(id)
    const slash = name.indexOf("/")
    const label = slash === -1 ? PI_PROVIDER_LABEL : name.slice(0, slash)
    tabs.set(label, [...(tabs.get(label) ?? []), id])
  }
  return [...tabs].map(([label, models]) => ({ label: label === PI_PROVIDER_LABEL ? label : label.charAt(0).toUpperCase() + label.slice(1), models }))
}

/** Row text: a Pi pick drops its provider segment, the tab already names it. */
function rowName(model: string): string {
  const name = displayName(model)
  return model.startsWith(`${PI_LITELLM_ID}/`) ? name.slice(name.indexOf("/") + 1) : name
}

/** One tab per provider (Ollama first), models sorted by display name, those the gateway does not list left out. */
function providerTabs(models: ModelsResponse): ProviderTab[] {
  const unavailable = new Set(models.unavailable)
  return [
    { label: "Ollama", models: models.ollama },
    ...models.providers.flatMap((provider) => provider.source === PI_MODEL_SOURCE ? piProviderTabs(qualifiedModelIds(provider)) : [{ label: provider.label, models: qualifiedModelIds(provider) }]),
  ].map((tab) => ({ label: tab.label, models: tab.models.filter((model) => !unavailable.has(model)).sort(byDisplayName) }))
}

export function ModelDropdown({ models, pickModels, loadError, selectedModel, onSelect, onProvidersChange, onTabOrderChange, onDefaultsChange, placement = "above", chatColumn, settingsView, harnessChoice }: ModelDropdownProps) {
  const own = useCompactLabel(chatColumn, models === null)
  const { rootRef, labelRef, contentRef } = own
  // Inside a conversation bar the bar decides (it knows the right side too), elsewhere the label measures itself
  const fit = useTopBarFit()
  const compact = fit ? fit.left : own.compact
  const settings = useModelSettings(onProvidersChange, onDefaultsChange)

  if (models === null) return loadError
    ? <span className="mx-2 text-xs text-ink-muted">Models unavailable</span>
    : <Skeleton className="mx-2 h-4 w-28" />

  const orderedProviders = orderProviders(providerTabs(pickModels ? pickModels(models) : models).filter((provider) => provider.models.length > 0), models.tab_order)
  const choices = providerTabs(models).flatMap((provider) => provider.models)
  const reorderProviders = (labels: string[]) => void onTabOrderChange?.(labels).catch((reason) => settings.setError(errorMessage(reason, "Could not save provider order")))
  const fullLabel = selectedModel ? displayName(selectedModel) : "Select model"

  return <div ref={rootRef} data-compact={compact} className="group/model min-w-0">
    <PopoverSelector
    triggerLabel={`Model: ${fullLabel}`}
    triggerClassName="h-8.5 gap-0 px-[11px]"
    triggerContent={<>
      <Cpu className="h-3 w-3 shrink-0" />
      <span ref={labelRef} data-extra-outer className="block max-w-[146px] overflow-hidden opacity-100 transition-[max-width,opacity] ease-[cubic-bezier(0.22,1,0.36,1)] motion-reduce:transition-none group-[[data-compact=true]:not(:hover):not(:focus-within)]/model:max-w-0 group-[[data-compact=true]:not(:hover):not(:focus-within)]/model:opacity-0">
        <span ref={contentRef} data-extra-inner className="block w-max pl-1.5">
          <span className="block max-w-[140px] truncate">{selectedModel ? shortName(selectedModel) : fullLabel}</span>
        </span>
      </span>
    </>}
    label="Model"
    categories={orderedProviders.map((provider) => ({ key: provider.label, label: provider.label, items: provider.models }))}
    itemKey={(model) => model}
    isSelected={(model) => model === selectedModel}
    renderItem={(model) => <span className="flex-1 truncate">{rowName(model)}</span>}
    onSelect={(model) => {
      // A catalog pick becomes the user's most recently used model; a proprietary harness's own model ids are no selectors
      if (choices.includes(model)) rememberLastModel(model)
      onSelect(model)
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
