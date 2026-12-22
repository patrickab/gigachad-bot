// A Pi tab's top bar and composer readouts: model and thinking controls, context use, session cost and cache share, the Factory button
// (in the tab bar's `brainstorm` slot) that reveals the file panel's Factory tab, and the composer's repo label, which opens the
// repo's `.docs` wiki view (./RepoWiki) when it has one.
// - Session cost: Pi's own for the main agent, the view's `subCost` (subagents and factory) in brackets; an unknown
//   `subCost` shows the unknown mark of `@/lib/domain/factory`, never 0
// - Active agents: the count is `stats.subActive`, the factory's active agent rows (`header.activeAgents`) the view counted; with an agent
//   window host (`useAgentWindow`) the count opens one `AgentLine` per row, each opening that agent's window
// - The side panel's bar (`PiPanelBar`) shows a Pi session's header or an agent thread's (./ThreadView), the latter with its harness choice
// - A Pi tab on an agent thread shows its harness choice before the thinking level, and its cost and cached share from the
//   thread's usage (`ThreadComposerUsage`, `useThreadUsage` of features/threads); a harness without cost shows the cached share only.
//   A Pi tab adds its subagents' and factory agents' cost in brackets (`subCost`), a docked thread does not
// - Context readout: a breakdown (any harness with `contextUsage`) opens `ContextUsagePopover`; without one it is the total alone
// - A thread's workspace controls (./useThreadWorkspace) come from a hook that renders nothing: it hands them to the bar's place
//   (`PiTopBarPlaceContext`), which the surface holding the bar (`app/_components/WorkspaceSurface.tsx`) provides and renders,
//   since features/pi may not import the navigation's slots
"use client"

import { ArrowLeft, Check, Factory, LoaderCircle, Plus } from "lucide-react"
import { createContext, useCallback, useContext, useEffect, useState, type ComponentProps, type ReactNode } from "react"
import { createPortal } from "react-dom"
import { StatusDot, type StatusTone } from "@/components/ui/StatusDot"
import { compactTokens, contextTone } from "@/features/chat/ContextUsage"
import { TopBarExtra, useTopBarFit } from "@/components/ui/TopBarFit"
import { ModelDropdown, type HarnessChoice } from "@/features/settings/ModelDropdown"
export type { HarnessChoice }
import { ReasoningSelector } from "@/features/settings/ReasoningSelector"
import { catalogOffering, gatewayModelId, selectorIdOf } from "@/lib/models"
import { PillPopover, usePillPopover } from "@/components/ui/PillPopover"
import { formatKnown, type FactoryAgentRow, type MaybeKnown } from "@/lib/domain/factory"
import { baseName } from "@/lib/paths"
import { setUserSetting, useUserSetting } from "@/lib/settings/userSettings"
import { cn } from "@/lib/utils"
import { PI_HARNESS } from "@/lib/domain/threads"
import type { ModelsResponse } from "@/lib/domain/types"
import type { PiModel } from "./types"
import type { ContextBreakdown } from "./contextUsage"
import { ContextUsagePopover } from "./ContextUsagePopover"
import { AgentLine } from "./AgentLine"
import { useAgentWindow, type OpenAgentWindow } from "./agentWindow"
import { RepoWikiPanel, useRepoDocsFolder } from "./RepoWiki"
import { useThreadUsage } from "@/features/threads/threadUsage"
import { PopoverSelector } from "@/components/ui/PopoverSelector"

/** The session's cost and the current context window use the top bar reads (F3). */
export interface PiSessionStats {
  cost: number
  /** Cost of the session's subagents and factory tasks, added by the view: the harness's own stats cover the main agent only; null: unknown. */
  subCost?: number | null
  /** Subagents and factory tasks of the session working now, added by the view. */
  subActive?: number
  /** Tokens over the whole session; `input` is uncached input. */
  tokens?: { input: number; output: number; cacheRead: number; cacheWrite: number }
  /** Absent without a model, `tokens`/`percent` null right after a compaction until the next reply. */
  contextUsage?: { tokens: number | null; contextWindow: number; percent: number | null }
}

/** The session's model and thinking level as a header shows and changes them, with every model Pi offers it (`get_available_models`). */
export interface PiModelControls {
  model: PiModel | null
  models: PiModel[]
  thinkingLevel: string | null
  /** Levels the model offers, `["off"]` (no selector) for a model without reasoning. */
  thinkingLevels: string[]
  onModel: (model: PiModel) => void
  onThinking: (level: string) => void
}

/** The session's model, thinking and usage. */
export interface PiSessionControls extends PiModelControls {
  stats: PiSessionStats | null
  /** What the context is made of (`useThreadContextBreakdown`); absent where the harness cannot tell. */
  context?: ContextBreakdown | null
}

/** The app's model dropdown as chats get it: the user's catalog, its saves, Manage models and default models. */
export type PiCatalogProps = Omit<ComponentProps<typeof ModelDropdown>, "selectedModel" | "onSelect" | "pickModels" | "chatColumn">

/**
 * The gateway's `<provider>/<id>` of a Pi model, how the catalog's selectors (`gatewayModelId`) name it. A model of Pi's provider `gateway`
 * (pi-host's gateway, for providers the session has no key for) is already named so: `gateway` + `openrouter/acme/x` is `openrouter/acme/x`.
 */
export function piGatewayId(model: PiModel): string {
  return model.provider === "gateway" ? model.id : `${model.provider}/${model.id}`
}

/** The model of `models` a catalog selector names, the session's own provider before `gateway`; null when the session offers none. */
export function piModelFor(models: PiModel[], selector: string): PiModel | null {
  const gatewayId = gatewayModelId(selector)
  const matches = models.filter((model) => piGatewayId(model) === gatewayId)
  return matches.find((model) => model.provider !== "gateway") ?? matches[0] ?? null
}

/** What a side panel's bar shows: a Pi session's header or an agent thread's, which adds its harness choice. */
export interface PiPanelHeader {
  tone: StatusTone
  sessionName?: string
  controls: PiModelControls & { stats: PiUsageStats | null; context?: ContextBreakdown | null; harnessSessionId?: string | null }
  activeAgents?: readonly FactoryAgentRow[]
  harnessChoice?: HarnessChoice
}

/**
 * The session's thinking level: the model's ladder as a labelled pill, `◐ high`, so it reads like the harness and model pills beside it.
 * Nothing for a model without reasoning (`["off"]`).
 */
export function PiThinkingSelector({ controls }: { controls: PiModelControls }) {
  const levels = controls.thinkingLevel && controls.thinkingLevels.length > 1 ? controls.thinkingLevels : []
  return <ReasoningSelector levels={levels} reasoningEffort={controls.thinkingLevel ?? ""} onReasoningChange={controls.onThinking} placement="below" />
}

/**
 * The pick list for a session's harness, as one tab.
 *
 * Pi is the special harness: it bundles many providers behind one catalog, so its sessions offer the catalog's Pi picks, per provider. Every
 * other harness (Claude, Codex) is a proprietary one provider, its models the whole list whatever the catalog holds: `label` names it.
 */
/** Pi bundles many providers under its id; any other harness (Claude, Codex) names only its own models. */
function bundlesProviders(harness: string, controls: PiModelControls): boolean {
  return controls.models.some((model) => model.provider !== harness)
}


/**
 * What the pick list offers: Pi's catalog picks per provider, or a proprietary harness's kept models as one tab named after it.
 *
 * Nothing kept yet (`picks` null) offers every model the harness has, so a fresh harness never opens empty.
 */
function offeringCatalog(catalog: ModelsResponse, harness: string, label: string, controls: PiModelControls, picks: string[] | null): ModelsResponse {
  const offered = catalogOffering(catalog, new Set(controls.models.map(piGatewayId)))
  if (bundlesProviders(harness, controls)) return offered
  const all = controls.models.map((model) => model.id)
  return { ...offered, providers: [{ provider_id: harness, label, models: picks ? all.filter((id) => picks.includes(id)) : all }] }
}

/** Manage models for a proprietary harness: every model it has, each kept in or left out of the pick list. */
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

/**
 * The session's model: the app's dropdown over the user's catalog (`modelProps`), as a chat's.
 *
 * Pi sessions offer the catalog's Pi picks and open Manage models like a chat's. A proprietary harness offers the models kept for it in the
 * browser, and its Manage models lists every model the harness has to keep or drop. Its name collapses where it would cover `chatColumn`.
 * Nothing until the harness names its models.
 */
export function PiModelDropdown({ controls, modelProps, chatColumn, harnessChoice }: {
  controls: PiModelControls
  modelProps: PiCatalogProps
  chatColumn?: HTMLElement | null
  /** The session's harness, switchable in Manage models: Pi's bundles providers, any other's models are its own. */
  harnessChoice?: HarnessChoice
}) {
  const picking = useHarnessModelPicking(controls, harnessChoice, modelProps.models)
  if (!picking) return null
  return <ModelDropdown {...modelProps} {...picking} chatColumn={chatColumn} harnessChoice={harnessChoice} />
}

/**
 * What a model dropdown picks from and selects for a harness session (`controls`): its pick list, selection and, for a proprietary
 * harness, its own Manage models. Null without controls, and without models unless the harness can still be switched away.
 *
 * A hook, not a component, so a bar that swaps between a chat's model and a harness's keeps one dropdown, open across the switch.
 */
export function useHarnessModelPicking(controls: PiModelControls | null | undefined, harnessChoice: HarnessChoice | undefined, catalog: ModelsResponse | null) {
  const harnessId = harnessChoice?.harness ?? controls?.models[0]?.provider ?? ""
  const label = harnessChoice?.harnesses.find(({ id }) => id === harnessId)?.label ?? harnessId
  // The models the user keeps per proprietary harness: the per-user `harness_models` setting.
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

/** `521$ (486$)` or `0.16$ (0.40$)`: the main agent's cost, then its subagents' and factory tasks' in brackets, left out when they cost
 * nothing to the cent; whole dollars from 10$. An unknown `subCost` shows as the unknown mark: `0.16$ (?)`. */
export function formatSessionCost(cost: number, subCost: number | null): string {
  const isSubCostShown = subCost === null || subCost >= 0.005
  return isSubCostShown ? `${formatDollars(cost)} (${formatDollars(subCost)})` : formatDollars(cost)
}

/** Share of the session's prompt tokens read from cache, null before any. */
export function cacheHitRate(tokens: PiSessionStats["tokens"]): number | null {
  if (!tokens) return null
  const prompt = tokens.input + tokens.cacheRead + tokens.cacheWrite
  return prompt > 0 ? tokens.cacheRead / prompt : null
}

const Dot = () => <span aria-hidden="true" className="px-1.5 text-ink-subtle">·</span>

function formatCached(rate: number | null) {
  return rate === null ? null : `${Math.round(rate * 100)}% cached`
}

/** The active agents count as a button opening one row per agent; a row opens that agent's window. */
function ActiveAgentsPopover({ agents, count, openAgentWindow }: { agents: readonly FactoryAgentRow[]; count: ReactNode; openAgentWindow: OpenAgentWindow }) {
  const popover = usePillPopover()
  const openAgent = (handle: string) => {
    popover.close()
    openAgentWindow(handle)
  }
  return (
    <PillPopover
      popover={popover}
      triggerLabel={`${agents.length} factory agents running`}
      triggerContent={count}
      triggerClassName="h-6 px-1.5 tabular-nums"
      label="Running factory agents"
      placement="below"
      align="center"
      portal="trigger"
      panelClassName="w-[32rem] max-h-[min(70vh,40rem)] overflow-y-auto p-1.5"
    >
      {agents.map((agent) => (
        <AgentLine
          key={agent.id}
          role={agent.type}
          name={agent.description}
          tier={agent.agent?.tier ?? null}
          tokens={agent.usage && { input: agent.usage.input, output: agent.usage.output }}
          cost={agent.usage?.cost ?? null}
          onOpen={() => openAgent(agent.id)}
        />
      ))}
    </PillPopover>
  )
}

/**
 * The top bar's readout as one line, `⟳2 · 62.8k (6%)`: running factory agents (only while some run), context tokens and use (F3)
 * toned by `contextTone`. Cost and cached share are in `PiComposerUsage`. Nothing before Pi reports them.
 * With `context` the context part opens its breakdown (`ContextUsagePopover`). With `activeAgents` and an agent window host the count
 * opens the agents' rows.
 */
export function PiUsage({ stats, context, harnessSessionId, activeAgents }: {
  stats: PiUsageStats | null
  context?: ContextBreakdown | null
  /** Shown in the breakdown. */
  harnessSessionId?: string | null
  activeAgents?: readonly FactoryAgentRow[]
}) {
  const compact = useTopBarFit()?.right ?? false
  const openAgentWindow = useAgentWindow()
  if (!stats) return null
  const usage = stats.contextUsage
  const active = stats.subActive ?? 0
  const tokens = usage ? (usage.tokens === null ? "?" : compactTokens(usage.tokens)) : null
  const percent = usage ? (usage.percent === null ? "?" : `${Math.round(usage.percent)}%`) : null
  const contextLabel = usage && `context ${tokens} tokens, ${percent} of ${compactTokens(usage.contextWindow)}`
  const label = [
    active > 0 && `${active} factory agents running`,
    contextLabel,
  ].filter(Boolean).join(", ")
  const readout = usage && <><TopBarExtra collapsed={compact}>{`${tokens} (`}</TopBarExtra>{percent}<TopBarExtra collapsed={compact}>)</TopBarExtra></>
  const tone = usage ? `inline-flex items-center ${contextTone(usage.tokens)}` : ""
  const activeCount = <span className="flex items-center gap-1"><LoaderCircle size={11} aria-hidden="true" className="animate-spin" />{active}</span>
  return (
    <span aria-label={label} className="flex shrink-0 items-center whitespace-nowrap px-3 text-xs tabular-nums text-ink-muted">
      {active > 0 && <>{openAgentWindow && activeAgents?.length
        ? <ActiveAgentsPopover agents={activeAgents} count={activeCount} openAgentWindow={openAgentWindow} />
        : activeCount}{usage && <Dot />}</>}
      {usage && (context
        ? <ContextUsagePopover breakdown={context} harnessSessionId={harnessSessionId} triggerContent={readout} triggerLabel={`Context breakdown, ${contextLabel}`} triggerClassName={tone} />
        : <span className={tone}>{readout}</span>)}
    </span>
  )
}

/** The session's cached share and cost before the composer's dictation button, `0.16$ (0.40$) · 75% cached`. */
export function PiComposerUsage({ stats }: { stats: PiSessionStats | null }) {
  if (!stats) return null
  const cached = formatCached(cacheHitRate(stats.tokens))
  const cost = formatSessionCost(stats.cost, stats.subCost === undefined ? 0 : stats.subCost)
  return (
    <span className="flex h-8 shrink-0 items-center whitespace-nowrap text-xs tabular-nums text-ink-muted">
      {cost}
      {cached && <><Dot />{cached}</>}
    </span>
  )
}

/**
 * An agent thread's cost and cached share before the composer's dictation button; nothing until its usage is read.
 * `subCost` (its subagents' and factory agents') shows in brackets, none while it is null or absent.
 */
export function ThreadComposerUsage({ threadId, subCost = null }: { threadId: string; subCost?: number | null }) {
  const { usage, cacheHitRate } = useThreadUsage(threadId)
  if (!usage) return null
  const ownCost = usage.costUsd
  const cost = ownCost === null ? null : subCost === null ? formatDollars(ownCost) : formatSessionCost(ownCost, subCost)
  const cached = formatCached(cacheHitRate)
  return (
    <span className="flex h-8 shrink-0 items-center whitespace-nowrap text-xs tabular-nums text-ink-muted">
      {cost}
      {cost && cached && <Dot />}
      {cached}
    </span>
  )
}

/**
 * The tab top bar's places a Pi tab fills: one pill each for the harness, the thinking level and the model, then where a chat's bar has
 * its reasoning selector, model dropdown and context readout.
 */
export interface PiTopBarSlots {
  /** The thread's harness; the harness selector renders only where it has one. */
  thinking: HTMLElement | null
  model: HTMLElement | null
  usage: HTMLElement | null
  brainstorm: HTMLElement | null
}

/** Shows `content` in the bar's place until the returned cleanup clears it, unless other content took over meanwhile. */
export type PiTopBarPlace = (content: ReactNode) => () => void

/** The place of a Pi tab's bar for a thread's workspace controls; outside a bar nothing is shown. */
export const PiTopBarPlaceContext = createContext<PiTopBarPlace>(() => () => {})

/** The content placed in a bar and the place to provide as `PiTopBarPlaceContext`; a cleanup clears only its own content. */
export function usePiTopBarPlace(): [placed: ReactNode, place: PiTopBarPlace] {
  const [placed, setPlaced] = useState<ReactNode>(null)
  const place = useCallback<PiTopBarPlace>((content) => {
    setPlaced(content)
    return () => setPlaced((current) => current === content ? null : current)
  }, [])
  return [placed, place]
}

/** Hands `content` to the bar's place while the caller is mounted; `content` is memoized by the caller, a new node re-renders the bar. */
export function usePlaceInPiTopBar(content: ReactNode): void {
  const place = useContext(PiTopBarPlaceContext)
  useEffect(() => place(content), [place, content])
}

const TOP_BAR_BUTTON = "flex size-8.5 items-center justify-center rounded-full text-ink-muted hover:text-ink hover:bg-hover transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-divider-strong disabled:opacity-40 disabled:pointer-events-none"

function FactoryButton({ onClick }: { onClick: () => void }) {
  return (
    <button type="button" aria-label="Factory" onClick={onClick} className={TOP_BAR_BUTTON}>
      <Factory aria-hidden className="h-4 w-4" />
    </button>
  )
}

/**
 * A Pi tab's controls in the tab's top bar, one pill per control: harness, thinking, model, then the context readout at the right.
 *
 * They show the running session's or thread's (`header`), or before it runs `controls` and `harnessChoice`, what a new one starts on.
 */
export function PiTopBar({ slots, header, controls, harnessChoice, modelProps }: {
  slots: PiTopBarSlots
  header: PiTopBarHeader | null
  controls?: PiModelControls
  harnessChoice?: HarnessChoice
  modelProps: PiCatalogProps
}) {
  const shown = header?.controls ?? controls
  const shownHarnessChoice = header ? header.harnessChoice : harnessChoice
  return <>
    {slots.thinking && shown && createPortal(<PiThinkingSelector controls={shown} />, slots.thinking)}
    {slots.model && createPortal(<>
      {shown && <PiModelDropdown controls={shown} modelProps={modelProps} chatColumn={header?.column} harnessChoice={shownHarnessChoice} />}
    </>, slots.model)}
    {slots.usage && header && createPortal(<PiUsage stats={header.controls.stats} context={header.controls.context} harnessSessionId={header.controls.harnessSessionId} activeAgents={header.activeAgents} />, slots.usage)}
    {slots.brainstorm && header?.onOpenFactory && createPortal(<FactoryButton onClick={header.onOpenFactory} />, slots.brainstorm)}
  </>
}

/** The session's live dot and folder at the composer's left, where an empty chat shows the project it starts a session in. */
/**
 * The mount a composer runs in, after its state: a `tone` dot, or `mark` (e.g. the session's live dot) when given.
 *
 * - A repo with a `.docs` folder makes its name a button that opens the docs' wiki view (./RepoWiki) in the file panel
 */
export function PiRepoLabel({ repo, tone, mark }: { repo: string; tone?: StatusTone; mark?: ReactNode }) {
  const docsFolder = useRepoDocsFolder(repo)
  const [isWikiOpen, setIsWikiOpen] = useState(false)
  const name = baseName(repo)
  return (
    <span className="flex h-8 min-w-0 items-center gap-1.5 px-2 text-xs text-ink-muted">
      {mark ?? (tone && <StatusDot tone={tone} />)}
      {docsFolder === null
        ? <span className="truncate">{name}</span>
        : <button type="button" aria-label={`Open the docs of ${name}`} onClick={() => setIsWikiOpen(true)}
          className="truncate rounded hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted">
          {name}
        </button>}
      {isWikiOpen && docsFolder !== null && <RepoWikiPanel docsFolder={docsFolder} onClose={() => setIsWikiOpen(false)} />}
    </span>
  )
}

/** What the top bar's readout reads of a session's stats: an agent thread has its context use only. */
export type PiUsageStats = Pick<PiSessionStats, "contextUsage" | "subActive">

/** What a side panel's bar shows: a Pi session's header or an agent thread's, which adds its harness choice. */
export interface PiPanelHeader {
  tone: StatusTone
  controls: PiModelControls & { stats: PiUsageStats | null; context?: ContextBreakdown | null; harnessSessionId?: string | null }
  activeAgents?: readonly FactoryAgentRow[]
  harnessChoice?: HarnessChoice
}

/** What a Pi tab's top bar shows of a running session or thread: a panel's header plus the turn column and the Factory button. */
export type PiTopBarHeader = PiPanelHeader & {
  /** The transcript's turn column, which the model dropdown's name makes way for like a chat's. */
  column?: HTMLElement | null
  /** Opens the right panel on the Factory tab; absent where there is no factory panel. */
  onOpenFactory?: () => void
}
/**
 * The header of a session or thread in a side panel (a workbench chat), one pill per control like a Pi tab's top bar: live dot, harness
 * (a thread's, when it has a choice), thinking, model, then the context readout and `actions`.
 */
export function PiPanelBar({ header, modelProps, actions }: { header: PiPanelHeader | null; modelProps: PiCatalogProps; actions?: ReactNode }) {
  const shown = header?.controls
  return (
    <div className="flex min-w-0 flex-1 items-center gap-1">
      {header && <span className="flex shrink-0 px-1"><StatusDot tone={header.tone} /></span>}
      {shown && <PiThinkingSelector controls={shown} />}
      {shown && <PiModelDropdown controls={shown} modelProps={modelProps} harnessChoice={header?.harnessChoice} />}
      <div className="ml-auto flex shrink-0 items-center">
        <PiUsage stats={header?.controls.stats ?? null} context={header?.controls.context} harnessSessionId={header?.controls.harnessSessionId} activeAgents={header?.activeAgents} />
        {actions}
      </div>
    </div>
  )
}
