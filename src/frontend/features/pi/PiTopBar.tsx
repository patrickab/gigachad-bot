// The controls and readouts of an agent session: its bar (harness, thinking level, model, agents, context use)
// in a Pi tab or a side panel, and the composer's cost, cached share and repo label.
"use client"

import { ArrowLeft, Check, Plus } from "lucide-react"
import { type ComponentProps, type ReactNode } from "react"
import { createPortal } from "react-dom"
import { SessionDot } from "@/components/ui/SessionDot"
import { StatusDot, type StatusTone } from "@/components/ui/StatusDot"
import { useHostAccess } from "@/contexts/SettingsContext"
import { TopBarExtra, useTopBarFit } from "@/components/ui/top-bar/TopBarFit"
import { ModelDropdown, type HarnessChoice } from "@/features/settings/ModelDropdown"
export type { HarnessChoice }
import { ReasoningSelector } from "@/features/settings/ReasoningSelector"
import { catalogOffering, selectorIdOf } from "@/lib/models"
import { formatKnown, type MaybeKnown } from "@/lib/domain/factory"
import { baseName } from "@/lib/paths"
import { setUserSetting, useUserSetting } from "@/lib/settings/userSettings"
import { cn, formatCount, contextTone } from "@/lib/utils"
import type { ModelsResponse } from "@/lib/domain/types"
import { piGatewayId, piModelFor, type PiModel } from "@/features/threads/piModels"
import type { ContextBreakdown } from "./contextUsage"
import { ContextUsagePopover } from "./ContextUsagePopover"
import { AgentsBehindCost, AgentsPopover, type FactoryAgents } from "@/features/threads/ThreadAgents"
import { useRepoDocsFolder } from "./repo-map/RepoDocs"
import { repoViews, toggleRepoMap } from "./repo-map/snapRepoMapView"
import { useThreadUsage } from "@/features/threads/threadUsage"

export interface PiUsageStats {
  /** Absent without a model, `tokens`/`percent` null right after a compaction until the next reply. */
  contextUsage?: { tokens: number | null; contextWindow: number; percent: number | null }
}

/** The session's model and thinking level as a header shows and changes them, with every model the harness offers. */
export interface PiModelControls {
  model: PiModel | null
  models: PiModel[]
  thinkingLevel: string | null
  /** Levels the model offers, `["off"]` (no selector) for a model without reasoning. */
  thinkingLevels: string[]
  onModel: (model: PiModel) => void
  onThinking: (level: string) => void
}

/** The app's model dropdown as chats get it: the user's catalog, its saves, Manage models and default models. */
export type PiCatalogProps = Omit<ComponentProps<typeof ModelDropdown>, "selectedModel" | "onSelect" | "pickModels">

export interface PiPanelHeader {
  tone: StatusTone
  sessionName?: string
  controls: PiModelControls & { stats: PiUsageStats | null; context?: ContextBreakdown | null; harnessSessionId?: string | null }
  /** The thread's factory work, whose agents show with its subagents. */
  factory?: FactoryAgents
  /** The thread whose agents show beside the context use. */
  threadId?: string
  harnessChoice?: HarnessChoice
}

/** The model's thinking levels as a labelled pill; nothing for a model without reasoning (`["off"]`). */
export function PiThinkingSelector({ controls }: { controls: PiModelControls }) {
  const levels = controls.thinkingLevel && controls.thinkingLevels.length > 1 ? controls.thinkingLevels : []
  return <ReasoningSelector levels={levels} reasoningEffort={controls.thinkingLevel ?? ""} onReasoningChange={controls.onThinking} />
}

/** Pi bundles many providers under its id; any other harness (Claude, Codex) names only its own models. */
function bundlesProviders(harness: string, controls: PiModelControls): boolean {
  return controls.models.some((model) => model.provider !== harness)
}

/** Pi's catalog picks per provider, or a proprietary harness's kept models as one tab, all of them while none are kept (`picks` null). */
function offeringCatalog(catalog: ModelsResponse, harness: string, label: string, controls: PiModelControls, picks: string[] | null): ModelsResponse {
  const offered = catalogOffering(catalog, new Set(controls.models.map(piGatewayId)))
  if (bundlesProviders(harness, controls)) return offered
  const all = controls.models.map((model) => model.id)
  return { ...offered, providers: [{ provider_id: harness, label, models: picks ? all.filter((id) => picks.includes(id)) : all }] }
}

function HarnessModelSettings({ label, models, picks, onPicks, back }: { label: string; models: string[]; picks: string[] | null; onPicks: (picks: string[]) => void; back: () => void }) {
  const kept = picks ?? models
  const toggle = (id: string) => onPicks(kept.includes(id) ? kept.filter((item) => item !== id) : [...kept, id])
  return <>
    <div className="flex items-center gap-2 border-b border-divider p-1.5">
      <button aria-label="Back to model selector" onClick={back} className="rounded-md px-2 py-1.5 text-ink-subtle hover:bg-surface-elevated hover:text-ink"><ArrowLeft className="h-3.5 w-3.5" /></button>
      <span className="text-xs text-ink">{label}</span>
      <span className="text-[10px] text-ink-subtle">{kept.length} of {models.length} added</span>
    </div>
    <div className="max-h-80 space-y-0.5 overflow-y-auto p-1.5">
      {models.map((id) => {
        const added = kept.includes(id)
        return <button key={id} onClick={() => toggle(id)} className={cn("flex w-full items-center justify-between gap-2 rounded-md px-2 py-1.5 text-xs hover:bg-surface-elevated", added ? "text-ink" : "text-ink-muted")}>
          <span className="min-w-0 truncate">{id}</span>
          {added ? <Check className="h-3.5 w-3.5 shrink-0" /> : <Plus className="h-3.5 w-3.5 shrink-0 text-ink-subtle" />}
        </button>
      })}
    </div>
  </>
}

/** The app's model dropdown for a harness session; nothing until the harness names its models. */
export function PiModelDropdown({ controls, modelProps, harnessChoice }: {
  controls: PiModelControls
  modelProps: PiCatalogProps
  harnessChoice?: HarnessChoice
}) {
  const picking = useHarnessModelPicking(controls, harnessChoice, modelProps.models)
  if (!picking) return null
  return <ModelDropdown {...modelProps} {...picking} harnessChoice={harnessChoice} />
}

/**
 * The model dropdown's pick list, selection and, for a proprietary harness, its own Manage models.
 * Null without controls, and without models unless the harness can still be switched.
 */
// A hook, so a bar that swaps between a chat's and a harness's model keeps one dropdown open across the switch
export function useHarnessModelPicking(controls: PiModelControls | null | undefined, harnessChoice: HarnessChoice | undefined, catalog: ModelsResponse | null) {
  const harnessId = harnessChoice?.harness ?? controls?.models[0]?.provider ?? ""
  const label = harnessChoice?.harnesses.find(({ id }) => id === harnessId)?.label ?? harnessId
  const [harnessModels] = useUserSetting("harness_models")
  if (!controls || (controls.models.length === 0 && !harnessChoice)) return null
  const ids = harnessModels[harnessId] ?? null
  const proprietary = !bundlesProviders(harnessId, controls)
  const savePicks = (next: string[]) => {
    setUserSetting("harness_models", { ...harnessModels, [harnessId]: next })
  }
  const current = controls.model ? piGatewayId(controls.model) : ""
  return {
    pickModels: (models: ModelsResponse) => offeringCatalog(models, harnessId, label, controls, ids),
    selectedModel: current && catalog ? selectorIdOf(catalog, current) : current,
    onSelect: (selector: string) => {
      const model = piModelFor(controls.models, selector)
      if (model) controls.onModel(model)
    },
    settingsView: proprietary
      ? (back: () => void) => <HarnessModelSettings label={label} models={controls.models.map((model) => model.id)} picks={ids} onPicks={savePicks} back={back} />
      : undefined,
  }
}

const WHOLE_DOLLAR_FROM = 10

function formatDollars(amount: MaybeKnown): string {
  return formatKnown(amount, (known) => `${known >= WHOLE_DOLLAR_FROM ? Math.round(known) : known.toFixed(2)}$`)
}

/** `0.16$ (0.40$)`: the main agent's cost, then its factory tasks' unless they round to nothing; `(?)` when unknown. */
function formatSessionCost(cost: number, subCost: number | null): string {
  const isSubCostShown = subCost === null || subCost >= 0.005
  return isSubCostShown ? `${formatDollars(cost)} (${formatDollars(subCost)})` : formatDollars(cost)
}

const Dot = () => <span aria-hidden="true" className="px-1.5 text-ink-subtle">·</span>

function formatCached(rate: number | null) {
  return rate === null ? null : `${Math.round(rate * 100)}% cached`
}

/** `62.8k (6%)`: the context use, which opens its breakdown with `context`; nothing while it is unknown. */
export function PiUsage({ stats, context, harnessSessionId }: {
  stats: PiUsageStats | null
  context?: ContextBreakdown | null
  harnessSessionId?: string | null
}) {
  const compact = useTopBarFit()?.right ?? false
  const usage = stats?.contextUsage
  if (!usage) return null
  const tokens = usage.tokens === null ? "?" : formatCount(usage.tokens)
  const percent = usage.percent === null ? "?" : `${Math.round(usage.percent)}%`
  const label = `context ${tokens} tokens, ${percent} of ${formatCount(usage.contextWindow)}`
  const readout = <><TopBarExtra collapsed={compact}>{`${tokens} (`}</TopBarExtra>{percent}<TopBarExtra collapsed={compact}>)</TopBarExtra></>
  const tone = `inline-flex items-center ${contextTone(usage.tokens)}`
  return (
    <span data-context-usage aria-label={label} className="flex shrink-0 items-center whitespace-nowrap pr-3 text-xs tabular-nums text-ink-muted first:pl-3">
      {context
        ? <ContextUsagePopover breakdown={context} harnessSessionId={harnessSessionId} triggerContent={readout} triggerLabel={`Context breakdown, ${label}`} triggerClassName={tone} />
        : <span className={tone}>{readout}</span>}
    </span>
  )
}

/** An agent thread's cost and cached share, with `subCost` (its factory agents') in brackets; a press lists its agents. Nothing until it used something. */
export function ThreadComposerUsage({ threadId, subCost = null, factory }: { threadId: string; subCost?: number | null; factory?: FactoryAgents }) {
  const { usage, cacheHitRate } = useThreadUsage(threadId)
  if (!usage) return null
  const ownCost = usage.costUsd
  const cost = ownCost === null ? null : subCost === null ? formatDollars(ownCost) : formatSessionCost(ownCost, subCost)
  const cached = formatCached(cacheHitRate)
  if (!cost && !cached) return null
  return (
    <AgentsBehindCost threadId={threadId} factory={factory} label={[cost, cached].filter(Boolean).join(", ")}>
      <span className="flex h-8 shrink-0 items-center whitespace-nowrap text-xs tabular-nums text-ink-muted">
        {cost}
        {cost && cached && <Dot />}
        {cached}
      </span>
    </AgentsBehindCost>
  )
}

/** The places of a tab's top bar that a Pi tab fills. */
export interface PiTopBarSlots {
  thinking: HTMLElement | null
  model: HTMLElement | null
  usage: HTMLElement | null
}

/** A Pi tab's controls in the top bar: the running thread's (`header`), or before it runs `controls` and `harnessChoice`. */
export function PiTopBar({ slots, header, controls, harnessChoice, modelProps }: {
  slots: PiTopBarSlots
  header: PiPanelHeader | null
  controls?: PiModelControls
  harnessChoice?: HarnessChoice
  modelProps: PiCatalogProps
}) {
  const shown = header?.controls ?? controls
  const shownHarnessChoice = header ? header.harnessChoice : harnessChoice
  return <>
    {slots.thinking && shown && createPortal(<PiThinkingSelector controls={shown} />, slots.thinking)}
    {slots.model && createPortal(<>
      {shown && <PiModelDropdown controls={shown} modelProps={modelProps} harnessChoice={shownHarnessChoice} />}
    </>, slots.model)}
    {slots.usage && header && createPortal(<>
      {header.threadId && <AgentsPopover threadId={header.threadId} factory={header.factory} />}
      <PiUsage stats={header.controls.stats} context={header.controls.context} harnessSessionId={header.controls.harnessSessionId} />
    </>, slots.usage)}
  </>
}

/** A session's live dot; a question or failure is the same mark as in the session lists. */
function HeaderDot({ tone }: { tone: StatusTone }) {
  return tone === "attention" ? <SessionDot state="needsYou" label="Needs you" /> : <StatusDot tone={tone} />
}

/** The folder a composer works in, after `mark` or a `tone` dot; its name opens the repository's map and docs. */
export function PiRepoLabel({ repo, tone, mark }: { repo: string; tone?: StatusTone; mark?: ReactNode }) {
  const docsFolder = useRepoDocsFolder(repo)
  const views = repoViews(useHostAccess(), docsFolder !== null)
  const name = baseName(repo)
  return (
    <span className="flex h-8 min-w-0 items-center gap-1.5 px-2 text-xs text-ink-muted">
      {mark ?? (tone && <HeaderDot tone={tone} />)}
      {views.length === 0
        ? <span className="truncate">{name}</span>
        : <button type="button" aria-label={`Explore ${name}`} onClick={() => toggleRepoMap(repo, views[0][0], docsFolder?.path ?? null)}
          className="truncate rounded hover:text-ink">
          {name}
        </button>}
    </span>
  )
}

/** The controls of a thread in a side panel, like a Pi tab's top bar, with a live dot and `actions`. */
export function PiPanelBar({ header, modelProps, actions }: { header: PiPanelHeader | null; modelProps: PiCatalogProps; actions?: ReactNode }) {
  const shown = header?.controls
  return (
    <div className="flex min-w-0 flex-1 items-center gap-1">
      {header && <span className="flex shrink-0 px-1"><HeaderDot tone={header.tone} /></span>}
      {shown && <PiThinkingSelector controls={shown} />}
      {/* A long model name gives way in a narrow panel */}
      {shown && <div className="min-w-0 [&_*]:min-w-0 [&_button]:max-w-full"><PiModelDropdown controls={shown} modelProps={modelProps} harnessChoice={header?.harnessChoice} /></div>}
      <div className="ml-auto flex shrink-0 items-center">
        {header?.threadId && <AgentsPopover threadId={header.threadId} factory={header.factory} />}
        <PiUsage stats={header?.controls.stats ?? null} context={header?.controls.context} harnessSessionId={header?.controls.harnessSessionId} />
        {actions}
      </div>
    </div>
  )
}
