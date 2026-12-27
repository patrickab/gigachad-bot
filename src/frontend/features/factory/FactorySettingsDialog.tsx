// The factory settings dialog: a repository's settings to read, and the user's factory models list to edit.
// - The settings are read-only here: `onEditConfig` opens the setup form, which commits them to the repository's `factory.yaml`
// - Save stores the models list, which every repository shares, and only when it changed
// - The new-task dialog borrows the model options and the loaders
// - Consumes `settings.get`, `models.get|set` and the gateway's model list
"use client"

import { useCallback, useState } from "react"
import { Settings, X } from "lucide-react"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import { StyledSelect } from "@/components/ui/StyledSelect"
import { ErrorText } from "@/components/ui/ErrorText"
import { IconButton } from "@/components/ui/IconButton"
import { errorMessage } from "@/lib/utils"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { useLoadWhile } from "@/hooks/useLoadWhile"
import { useResetOnOpen } from "@/hooks/useResetOnChange"
import { callFactory, fetchModels } from "@/lib/client"
import type { ModelsResponse } from "@/lib/domain/types"
import { gatewayModelId, modelGroups } from "@/lib/models"
import type { FactoryModelList, FactoryRepoSettings, FactoryRoles, FactoryTier } from "@/lib/domain/factory"
import { FACTORY_TIERS } from "@/lib/domain/factory"
import { Field } from "@/components/ui/Field"
import { PRIMARY_BUTTON_CLASS, QUIET_BUTTON_CLASS } from "@/components/ui/controlClasses"

const TIER_MODEL_LABELS: Record<FactoryTier, string> = { cheap: "Cheap model", mini: "Mini model", small: "Small model", big: "Big model", huge: "Huge model" }

const ROLE_LABELS: Record<keyof FactoryRoles, string> = {
  coder: "Coder tiers, default last", reviewer: "Reviewer", orchestrator: "Orchestrator", scout: "Scout", architect: "Architect", explainer: "Explainer",
}
const ROLES = Object.keys(ROLE_LABELS) as (keyof FactoryRoles)[]

const SHORT_COMMIT_LENGTH = 7

/** Every model of the chat model selector the gateway serves, sorted, as the `<provider>/<id>` Pi's registry resolves: what the factory models list can add. */
export function factoryModelIds(catalog: ModelsResponse | null): string[] {
  if (!catalog) return []
  const selectors = modelGroups(catalog).flatMap((group) => group.models)
  return [...new Set(selectors.map(gatewayModelId))].sort((a, b) => a.localeCompare(b))
}

/** The user's factory models through the core: the only models a task may use. */
export async function loadFactoryModels(): Promise<string[]> {
  return (await callFactory<FactoryModelList>("models.get", {})).models
}

/** Where a task would start while the factory models list is empty: the core refuses it. */
export const NO_FACTORY_MODELS = "No factory models are set (add them in the factory settings)"

/**
 * Options of an agent's model select: `fallback` for no model (the value ""), then the factory models list. A `selected`
 * model that is not on the list stays selectable, marked.
 */
export function agentModelOptions(fallback: string, models: readonly string[], selected: string): { value: string; label: string }[] {
  const options = [{ value: "", label: fallback }, ...models.map((model) => ({ value: model, label: model }))]
  if (selected === "" || models.includes(selected)) return options
  return [...options, { value: selected, label: `${selected} (not in the list)` }]
}

/** The repo's settings through the core. */
export function loadRepoSettings(repo: string): Promise<FactoryRepoSettings> {
  return callFactory<FactoryRepoSettings>("settings.get", { repo })
}

interface SettingRow {
  label: string
  value: string
  /** The repository does not set it, so it follows the factory's defaults. */
  isDefault: boolean
}

function settingRows({ stored, resolved }: FactoryRepoSettings): SettingRow[] {
  return [
    // A factory release older than a tier does not name its model
    ...FACTORY_TIERS.filter((tier) => resolved.models[tier] !== undefined).map((tier) => ({ label: TIER_MODEL_LABELS[tier], value: resolved.models[tier], isDefault: stored.models?.[tier] === undefined })),
    ...ROLES.map((role) => ({ label: ROLE_LABELS[role], value: [resolved.roles[role]].flat().join(", "), isDefault: stored.roles?.[role] === undefined })),
    { label: "Preview", value: resolved.preview ? "on" : "off", isDefault: stored.preview === undefined },
    { label: "Max rounds", value: String(resolved.maxRounds), isDefault: stored.maxRounds === undefined },
  ]
}

/** Where the settings come from and how they change. */
function sourceHint(source: FactoryRepoSettings["source"]): string {
  if (source === null) return "The factory's defaults: the default branch has no factory.yaml."
  return `From ${source.path} on ${source.branch} (${source.commit.slice(0, SHORT_COMMIT_LENGTH)}).`
}

function RepoSettings({ settings, onEdit }: { settings: FactoryRepoSettings; onEdit: () => void }) {
  return (
    <section aria-label="Repository settings" className="flex flex-col gap-3">
      <div className="flex items-center justify-between gap-3">
        <p className="text-xs text-ink-subtle">{sourceHint(settings.source)}</p>
        <button type="button" onClick={onEdit} className={`${QUIET_BUTTON_CLASS} shrink-0`}>Edit</button>
      </div>
      {/* Scrolls by itself, so Save stays in reach in a short window. The faded edge shows that rows follow; the padding
          lifts the last row out of it */}
      <dl className="-mb-6 grid max-h-[30vh] grid-cols-2 gap-x-3 gap-y-2 overflow-y-auto pb-10 [mask-image:linear-gradient(to_bottom,black_calc(100%-2.5rem),transparent)]">
        {settingRows(settings).map(({ label, value, isDefault }) => (
          <div key={label} className="flex min-w-0 flex-col gap-0.5">
            <dt className="text-[11px] text-ink-subtle">{label}</dt>
            <dd className="break-words text-xs text-ink-muted">
              {value}{isDefault && <span className="text-ink-faint"> (default)</span>}
            </dd>
          </div>
        ))}
      </dl>
    </section>
  )
}

/** The factory models list: each model removable, more added from the models gigachad knows (`known`). */
function FactoryModelsField({ models, known, onChange }: { models: readonly string[]; known: readonly string[]; onChange: (models: string[]) => void }) {
  const addable = known.filter((model) => !models.includes(model))
  return (
    <Field label="Models">
      {models.length > 0 && (
        <ul aria-label="Factory models" className="flex flex-col">
          {models.map((model) => (
            <li key={model} className="group flex h-7 items-center gap-2 pl-2.5 text-xs text-ink-muted">
              <span className="min-w-0 flex-1 truncate">{model}</span>
              <IconButton
                icon={X}
                label={`Remove ${model}`}
                onClick={() => onChange(models.filter((kept) => kept !== model))}
                className="opacity-0 group-hover:opacity-100 focus-visible:opacity-100"
              />
            </li>
          ))}
        </ul>
      )}
      <StyledSelect
        quiet
        ariaLabel="Add model"
        value=""
        options={[{ value: "", label: "Add model" }, ...addable.map((model) => ({ value: model, label: model }))]}
        onChange={(model) => { if (model) onChange([...models, model]) }}
      />
    </Field>
  )
}

/** Modal that shows the factory settings of the repo at path `repo` and edits the user's factory models list. */
export function FactorySettingsDialog({ repo, open, onClose, onEditConfig }: { repo: string; open: boolean; onClose: () => void; onEditConfig: () => void }) {
  const [settings, setSettings] = useState<FactoryRepoSettings | null>(null)
  const [settingsError, setSettingsError] = useState("")
  const [catalog, setCatalog] = useState<ModelsResponse | null>(null)
  const [modelError, setModelError] = useState("")
  /** The factory models list as edited and as the core holds it, null until loaded. */
  const [factoryModels, setFactoryModels] = useState<string[] | null>(null)
  const [savedFactoryModels, setSavedFactoryModels] = useState<string[] | null>(null)
  const [factoryModelsError, setFactoryModelsError] = useState("")
  const { run: persist, pending: isSaving, error: saveError, setError: setSaveError } = useAsyncAction(async () => {
    const isModelsListChanged = factoryModels?.join("\n") !== savedFactoryModels?.join("\n")
    if (isModelsListChanged) await callFactory<FactoryModelList>("models.set", { models: factoryModels })
    onClose()
  }, "Could not save the factory models")

  // Every opening reloads, so a discarded edit never lingers.
  useResetOnOpen(open, () => {
    setSettings(null)
    setSettingsError("")
    setCatalog(null)
    setModelError("")
    setFactoryModels(null)
    setSavedFactoryModels(null)
    setFactoryModelsError("")
    setSaveError("")
  })

  const loadSettings = useCallback(() => loadRepoSettings(repo), [repo])
  useLoadWhile(open, loadSettings, setSettings, (cause) => setSettingsError(errorMessage(cause, "Could not load the settings")))
  useLoadWhile(open, fetchModels, setCatalog, (cause) => setModelError(errorMessage(cause, "Could not load Pi models")))
  useLoadWhile(open, loadFactoryModels, (models) => {
    setFactoryModels(models)
    setSavedFactoryModels(models)
  }, (cause) => setFactoryModelsError(errorMessage(cause, "Could not load the factory models")))

  const isLoadingSettings = settings === null && settingsError === ""
  const save = () => {
    if (!isSaving) void persist()
  }

  return (
    <FloatingWindow open={open} variant="form" onClose={onClose} icon={Settings} title="Factory settings">
      <form onSubmit={(event) => { event.preventDefault(); save() }} className="flex flex-col gap-4">
        {isLoadingSettings && <div role="status" className="py-8 text-center text-xs text-ink-faint">Loading settings</div>}
        {settings && <RepoSettings settings={settings} onEdit={onEditConfig} />}
        <ErrorText>{settingsError}</ErrorText>
        {factoryModels && <FactoryModelsField models={factoryModels} known={factoryModelIds(catalog)} onChange={setFactoryModels} />}
        <ErrorText>{factoryModelsError}</ErrorText>
        <ErrorText>{modelError}</ErrorText>
        <ErrorText>{saveError}</ErrorText>
        <div className="flex items-center justify-end gap-2">
          <button type="button" onClick={onClose} className={QUIET_BUTTON_CLASS}>Cancel</button>
          <button type="submit" disabled={isSaving} className={PRIMARY_BUTTON_CLASS}>Save</button>
        </div>
      </form>
    </FloatingWindow>
  )
}
