// The "Manage models" view of the model picker: providers and their models, the picks from Pi, the default models.
// - Pi's rows also carry the sign-ins to its model providers (`features/sign-in`), for a login with host access only
// - Every change of providers or models is saved at once; default models are drafted and saved as the picker closes
"use client"

import { ArrowLeft, Check, ChevronDown, ChevronRight, Plus, Search, Trash2 } from "lucide-react"
import { useState } from "react"
import { ModelSettingsError, type ModelSettings } from "./useModelSettings"
import { displayName, PI_MODEL_SOURCE, selectorIdOf } from "@/lib/models"
import type { ModelDefaults, ModelProvider, ModelsResponse, PiCatalog } from "@/lib/domain/types"
import type { Login } from "@/lib/client"
import { cn } from "@/lib/utils"
import { ErrorText } from "@/components/ui/ErrorText"
import { StyledSelect } from "@/components/ui/StyledSelect"
import { useHostAccess } from "@/contexts/SettingsContext"
import { loginsResource } from "@/features/sign-in/loginsResource"
import { LoginStateDot, SignInControl } from "@/features/sign-in/SignInControl"
import { SignInDialog } from "@/features/sign-in/SignInDialog"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { usePreviewModels } from "@/hooks/usePreviewModels"
import { useResourceOnMount } from "@/hooks/useResource"

/** Provider/model admin view of the model dropdown: providers, Pi picks and default models. */
export function ModelSettingsPanel({ settings, models, choices }: { settings: ModelSettings; models: ModelsResponse; choices: string[] }) {
  const segmentClass = (active: boolean) => cn("flex-1 rounded-md px-2 py-1.5 text-xs transition-colors", active ? "bg-surface-elevated text-ink shadow-[var(--shadow-sm)]" : "text-ink-subtle hover:text-ink")
  return <>
    <div className="border-b border-divider p-1.5">
      <div className="flex rounded-lg bg-paper p-0.5">
        <button aria-label="Back to model selector" onClick={() => settings.setConfiguring(false)} className="rounded-md px-2 py-1.5 text-ink-subtle hover:bg-surface-elevated hover:text-ink"><ArrowLeft className="h-3.5 w-3.5" /></button>
        <button onClick={() => settings.setSettingsTab("providers")} className={segmentClass(settings.settingsTab === "providers")}>Providers / Models</button>
        <button onClick={() => settings.setSettingsTab("defaults")} className={segmentClass(settings.settingsTab === "defaults")}>Default Models</button>
      </div>
    </div>
    {settings.settingsTab === "providers"
      ? <ProviderSettings providers={models.providers} piCatalog={settings.piCatalog} onChange={settings.persist} onLoginsChanged={() => void settings.refreshPiCatalog()} />
      : <DefaultModels defaults={settings.draftDefaults ?? models.defaults} models={models} choices={choices} onChange={settings.updateDefaults} />}
    <ModelSettingsError error={settings.error} />
  </>
}

function AddProvider({ onAdd }: { onAdd: (label: string, providerId: string) => void }) {
  const [label, setLabel] = useState("")
  const [providerId, setProviderId] = useState("")
  const submit = () => onAdd(label, providerId)

  return <div className="grid grid-cols-[1fr_1fr_auto] gap-1 border-t border-divider pt-2">
    <input autoFocus value={label} onChange={(event) => setLabel(event.target.value)} placeholder="Label" className="min-w-0 rounded border border-divider bg-paper px-2 py-1.5 text-xs text-ink outline-none" />
    <input value={providerId} onChange={(event) => setProviderId(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter") submit() }} placeholder="Provider ID" className="min-w-0 rounded border border-divider bg-paper px-2 py-1.5 text-xs text-ink outline-none" />
    <button aria-label="Add provider" onClick={submit} className="rounded p-1.5 text-ink-muted hover:bg-surface-elevated hover:text-ink"><Plus className="h-4 w-4" /></button>
  </div>
}

function ProviderRow({ provider, expanded, onToggle, onAddModel, onDeleteModel, onDeleteProvider }: {
  provider: ModelProvider
  expanded: boolean
  onToggle: () => void
  onAddModel: (model: string) => void
  onDeleteModel: (model: string) => void
  onDeleteProvider: () => void
}) {
  const [model, setModel] = useState("")
  const submit = () => { onAddModel(model); setModel("") }

  return <div className="group rounded-md hover:bg-surface-elevated">
    <div className="flex items-center">
      <button aria-label={`${expanded ? "Collapse" : "Expand"} ${provider.label}`} onClick={onToggle} className="p-2 text-ink-subtle hover:text-ink">{expanded ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}</button>
      <button onClick={onToggle} className="flex min-w-0 flex-1 items-baseline gap-2 py-2 text-left"><span className="truncate text-xs text-ink">{provider.label}</span><span className="shrink-0 text-[10px] text-ink-subtle">{provider.models.length} {provider.models.length === 1 ? "model" : "models"}</span></button>
      <button aria-label={`Delete ${provider.label}`} onClick={onDeleteProvider} className="mr-1 rounded p-1.5 text-ink-subtle opacity-0 transition-opacity group-hover:opacity-100 focus:opacity-100 hover:text-danger"><Trash2 className="h-3.5 w-3.5" /></button>
    </div>
    {expanded && <div className="border-t border-divider px-2 pb-2 pt-1">
      {provider.models.map((item) => <div key={item} className="group flex items-center rounded-md px-2 py-1.5 text-xs text-ink hover:bg-surface-elevated"><span className="min-w-0 flex-1 truncate">{item}</span><button aria-label={`Delete ${item}`} onClick={() => onDeleteModel(item)} className="opacity-0 transition-opacity group-hover:opacity-100 focus:opacity-100 text-ink-subtle hover:text-danger"><Trash2 className="h-3.5 w-3.5" /></button></div>)}
      <div className="mt-1 flex gap-1 border-t border-divider pt-2"><input value={model} onChange={(event) => setModel(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter") submit() }} aria-label="Model name" className="min-w-0 flex-1 rounded border border-divider bg-paper px-2 py-1.5 text-xs text-ink outline-none" /><button aria-label="Add model" onClick={submit} className="rounded px-2 text-ink-muted hover:bg-surface-elevated hover:text-ink"><Plus className="h-4 w-4" /></button></div>
    </div>}
  </div>
}

/** `providers` with the models of the provider labelled `label` replaced by `models(current)`. */
const patchProvider = (providers: ModelProvider[], label: string, models: (current: string[]) => string[]): ModelProvider[] =>
  providers.map((item) => item.label === label ? { ...item, models: models(item.models) } : item)

/** Picks models out of Pi's own logins, including OAuth subscription plans.
 *
 * Every pick lands in the same provider catalog as a hand-entered provider:
 * one `Pi` row prefixed `litellm_proxy`, which the backend routes to genai-host's
 * gateway, and the selector shows a single Pi tab instead of a tab per login.
 * Nothing downstream of the catalog needs to know Pi exists. The picker still
 * browses by login, because that is how Pi holds credentials; only the
 * destination row is shared.
 */
function PiSection({ catalog, onLoginsChanged, ...picks }: {
  catalog: PiCatalog | null
  providers: ModelProvider[]
  onChange: (next: ModelProvider[]) => Promise<boolean>
  onLoginsChanged: () => void
}) {
  const hasHostAccess = useHostAccess()
  if (!catalog?.installed) return null
  if (!catalog.online) return <p className="border-t border-divider px-3 py-2 text-[10px] text-ink-subtle">genai-host is set up but its gateway is not answering on {catalog.gateway}. Start it with run-genai-host.sh to add subscription models.</p>

  return <div className="border-t border-divider">
    <p className="px-3 pb-1 pt-2 text-[10px] uppercase tracking-wide text-ink-subtle">From Pi</p>
    {hasHostAccess
      ? <PiProvidersWithLogins catalog={catalog} onLoginsChanged={onLoginsChanged} {...picks} />
      : <PiProviders catalog={catalog} rows={catalog.providers} {...picks} />}
  </div>
}

type PiProviderRow = PiCatalog["providers"][number] & { login?: Login }

const providerLoginId = (providerId: string) => `provider:${providerId}`

/** The catalog's providers with their logins, then those signed in to without a model for chats. */
function piProviderRows(catalog: PiCatalog, logins: Login[]): PiProviderRow[] {
  const withModels = catalog.providers.map((provider) => ({ ...provider, login: logins.find(({ id }) => id === providerLoginId(provider.id)) }))
  const withoutModels = logins.filter((login) => login.state !== "signed_out" && !withModels.some((row) => row.login === login))
  return [...withModels, ...withoutModels.map((login) => ({ id: login.id, label: login.label, models: [], login }))]
}

/** The Pi providers for a login with host access: which are signed in, and a further one to sign in to. */
function PiProvidersWithLogins({ catalog, onLoginsChanged, ...picks }: {
  catalog: PiCatalog
  providers: ModelProvider[]
  onChange: (next: ModelProvider[]) => Promise<boolean>
  onLoginsChanged: () => void
}) {
  const { value: logins, error } = useResourceOnMount(loginsResource("provider"))
  return <>
    <PiProviders catalog={catalog} rows={piProviderRows(catalog, logins ?? [])} onLoginsChanged={onLoginsChanged} {...picks} />
    {logins && <SignInToFurther logins={logins.filter(({ state }) => state === "signed_out")} onDone={onLoginsChanged} />}
    <ErrorText className="px-3 pb-2">{error}</ErrorText>
  </>
}

const scrollIntoView = (element: HTMLElement | null) => element?.scrollIntoView?.({ block: "nearest" })

/** Finds one of the many providers not signed in to; the list shows only once asked for. */
function SignInToFurther({ logins, onDone }: { logins: Login[]; onDone: () => void }) {
  const [isSearching, setIsSearching] = useState(false)
  const [query, setQuery] = useState("")
  const [signingIn, setSigningIn] = useState<string | null>(null)
  const closeSearch = () => { setIsSearching(false); setQuery("") }
  useEscapeLayer(closeSearch, isSearching)
  const found = logins.filter(({ label }) => label.toLowerCase().includes(query.trim().toLowerCase()))

  return <div className="p-1.5 pt-0">
    {isSearching ? <div ref={scrollIntoView} className="border-t border-divider">
      <div className="flex items-center gap-2 border-b border-divider/50 px-2">
        <Search className="h-3.5 w-3.5 shrink-0 text-ink-faint" />
        <input autoFocus aria-label="Find a provider" value={query} onChange={(event) => setQuery(event.target.value)} autoComplete="off" spellCheck={false} className="h-9 min-w-0 flex-1 bg-transparent text-xs text-ink outline-none" />
      </div>
      <div className="mt-1 h-40 overflow-y-auto">
        {found.map(({ id, label }) => <button key={id} onClick={() => setSigningIn(id)} className="block w-full truncate rounded-md px-2 py-1.5 text-left text-xs text-ink-muted outline-none hover:bg-surface-elevated hover:text-ink focus-visible:bg-surface-elevated focus-visible:text-ink">{label}</button>)}
        {found.length === 0 && <p className="px-2 py-1.5 text-xs text-ink-subtle">No provider found</p>}
      </div>
    </div> : <button onClick={() => setIsSearching(true)} className="flex w-full items-center gap-1 rounded-md px-2 py-2 text-xs text-ink-muted hover:bg-surface-elevated hover:text-ink"><Plus className="h-3.5 w-3.5" /> Sign in to a provider</button>}
    {signingIn && <SignInDialog login={signingIn} onClose={() => setSigningIn(null)} onDone={() => { setSigningIn(null); closeSearch(); onDone() }} />}
  </div>
}

// The backend answers no Pi row before the first pick, so the pick that creates it names it
const NEW_PI_ROW_LABEL = "Pi"

/** One row per provider: open, it shows its login, if `rows` brings one, and its models to pick. */
function PiProviders({ catalog, rows, providers, onChange, onLoginsChanged }: {
  catalog: PiCatalog
  rows: PiProviderRow[]
  providers: ModelProvider[]
  onChange: (next: ModelProvider[]) => Promise<boolean>
  onLoginsChanged?: () => void
}) {
  const [expanded, setExpanded] = useState<string | null>(null)
  // A hand-entered provider under the new row's label takes the picks: two rows of one label would overwrite each other
  const piRow = providers.find((item) => item.source === PI_MODEL_SOURCE) ?? providers.find((item) => item.label === NEW_PI_ROW_LABEL)
  const piModels = piRow?.models ?? []
  const toggle = (modelId: string) => {
    if (!piRow) return onChange([...providers, { label: NEW_PI_ROW_LABEL, provider_id: catalog.provider_id, source: PI_MODEL_SOURCE, models: [modelId] }])
    return onChange(patchProvider(providers, piRow.label, (models) => models.includes(modelId) ? models.filter((value) => value !== modelId) : [...models, modelId]))
  }

  return <div className="max-h-64 space-y-0.5 overflow-y-auto p-1.5 pt-0">
    {rows.map((provider) => {
      const picked = provider.models.filter((model) => piModels.includes(model.id))
      const hasModels = provider.models.length > 0
      const open = expanded === provider.id
      return <div key={provider.id} className="rounded-md hover:bg-surface-elevated">
        <button onClick={() => setExpanded(open ? null : provider.id)} className="flex w-full items-center">
          <span className="p-2 text-ink-subtle">{open ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}</span>
          <span className="flex min-w-0 flex-1 items-baseline gap-2 py-2 text-left"><span className="truncate text-xs text-ink">{provider.label}</span><span className="shrink-0 text-[10px] text-ink-subtle">{hasModels ? `${picked.length} of ${provider.models.length} added` : "no models for chats"}</span></span>
          {provider.login && <span className="flex shrink-0 px-2"><LoginStateDot state={provider.login.state} /></span>}
        </button>
        {open && <div className="border-t border-divider px-2 pb-2 pt-1">
          {provider.login && <div className="px-2 py-1"><SignInControl login={provider.login.id} onChanged={onLoginsChanged} /></div>}
          {provider.models.map((model) => {
            const added = piModels.includes(model.id)
            return <button key={model.id} onClick={() => void toggle(model.id)} className={cn("flex w-full items-center justify-between gap-2 rounded-md px-2 py-1.5 text-xs hover:bg-surface-elevated", added ? "text-ink" : "text-ink-muted")}>
              <span className="min-w-0 truncate">{displayName(model.id)}</span>
              {added ? <Check className="h-3.5 w-3.5 shrink-0" /> : <Plus className="h-3.5 w-3.5 shrink-0 text-ink-subtle" />}
            </button>
          })}
        </div>}
      </div>
    })}
  </div>
}

function ProviderSettings({ providers, piCatalog, onChange, onLoginsChanged }: { providers: ModelProvider[]; piCatalog: PiCatalog | null; onChange: (next: ModelProvider[]) => Promise<boolean>; onLoginsChanged: () => void }) {
  const [expanded, setExpanded] = useState<string | null>(null)
  const [adding, setAdding] = useState(false)
  const addProvider = async (labelInput: string, providerIdInput: string) => {
    const label = labelInput.trim(), provider_id = providerIdInput.trim()
    if (!label || !provider_id || providers.some((provider) => provider.label.toLowerCase() === label.toLowerCase())) return
    if (await onChange([...providers, { label, provider_id, models: [] }])) setAdding(false)
  }
  return <div className="max-h-[70vh] overflow-y-auto">
    <div className="space-y-0.5 p-1.5">
      {providers.map((provider) => <ProviderRow key={provider.label} provider={provider} expanded={expanded === provider.label} onToggle={() => setExpanded(expanded === provider.label ? null : provider.label)} onAddModel={(model) => { const value = model.trim(); if (value && !provider.models.includes(value)) void onChange(patchProvider(providers, provider.label, (current) => [...current, value])) }} onDeleteModel={(model) => void onChange(patchProvider(providers, provider.label, (current) => current.filter((value) => value !== model)))} onDeleteProvider={() => void onChange(providers.filter((item) => item.label !== provider.label))} />)}
      {adding ? <AddProvider onAdd={(label, id) => void addProvider(label, id)} /> : <button onClick={() => setAdding(true)} className="flex w-full items-center gap-1 rounded-md px-2 py-2 text-xs text-ink-muted hover:bg-surface-elevated hover:text-ink"><Plus className="h-3.5 w-3.5" /> Add provider</button>}
    </div>
    <PiSection catalog={piCatalog} providers={providers} onChange={onChange} onLoginsChanged={onLoginsChanged} />
  </div>
}

function DefaultModels({ defaults, models, choices, onChange }: { defaults: ModelDefaults; models: ModelsResponse; choices: string[]; onChange: (next: ModelDefaults) => void }) {
  const preview = usePreviewModels()
  const labels: Record<keyof ModelDefaults, string> = { small_model: "Small / fast", vision_model: "Vision / OCR" }
  // What runs, which in a preview may differ from the saved model
  const shown = (stored: string) => {
    const running = stored && preview.runs(stored)
    return running === stored ? stored : selectorIdOf(models, running)
  }
  const pick = (key: keyof ModelDefaults, model: string) => {
    // Drafted at once: closing the panel saves, maybe before the preview has answered
    onChange({ ...defaults, [key]: model })
    preview.pick(model, () => {})
  }
  return <div className="space-y-2 p-2">
    {(Object.keys(labels) as (keyof ModelDefaults)[]).map((key) => {
      const value = shown(defaults[key])
      const options = (value && !choices.includes(value) && value !== defaults[key] ? [value, ...choices] : choices).map((model) => ({ value: model, label: model }))
      return <label key={key} className="block">
        <span className="mb-1 block px-1 text-[10px] text-ink-subtle">{labels[key]}</span>
        <StyledSelect ariaLabel={`${labels[key]} model`} value={value} options={options} onChange={(model) => pick(key, model)} />
      </label>
    })}
  </div>
}
