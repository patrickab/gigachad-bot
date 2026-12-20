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
// - Context readout: a Pi breakdown opens `ContextUsagePopover`; a thread on another harness (Claude Code) has a total only, which its
//   readout's tooltip notes
"use client"

import { Factory, LoaderCircle } from "lucide-react"
import { useState, type ComponentProps, type ReactNode } from "react"
import { createPortal } from "react-dom"
import { StatusDot, type StatusTone } from "@/components/ui/StatusDot"
import { compactTokens, contextTone } from "@/features/chat/ContextUsage"
import { TopBarExtra, useTopBarFit } from "@/components/ui/TopBarFit"
import { ModelDropdown } from "@/features/settings/ModelDropdown"
import { ReasoningSelector } from "@/features/settings/ReasoningSelector"
import { catalogOffering, gatewayModelId, selectorIdOf } from "@/lib/models"
import { PillPopover, usePillPopover } from "@/components/ui/PillPopover"
import { formatKnown, type FactoryAgentRow, type MaybeKnown } from "@/lib/domain/factory"
import { baseName } from "@/lib/paths"
import { PI_HARNESS } from "@/lib/domain/threads"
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
  /** What the context is made of, from the user's `context-usage` extension; absent without it. */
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

/** What a session view's header shows. */
export interface PiSessionHeader {
  tone: StatusTone
  sessionName: string | undefined
  controls: PiSessionControls
  /** The transcript's turn column, which the model dropdown's name makes way for like a chat's. */
  column: HTMLElement | null
  /** The factory agents of the session running now, as `waves.list` marks them `active`; `stats.subActive` counts them. */
  activeAgents?: readonly FactoryAgentRow[]
  /** Opens the right panel on the Factory tab; absent where the session has no factory panel. */
  onOpenFactory?: () => void
}

/** The session's thinking level: the chats' reasoning selector over the model's ladder. Nothing for a model without reasoning (`["off"]`). */
export function PiThinkingSelector({ controls }: { controls: PiModelControls }) {
  const levels = controls.thinkingLevel && controls.thinkingLevels.length > 1 ? controls.thinkingLevels : []
  return <ReasoningSelector levels={levels} reasoningEffort={controls.thinkingLevel ?? ""} onReasoningChange={controls.onThinking} placement="below" />
}

/**
 * The session's model: the app's dropdown over the user's catalog (`modelProps`), as a chat's.
 *
 * It offers the catalog models Pi offers the session, shows the session's model by its catalog selector, and opens Manage models and default
 * models like a chat's. Its name collapses where it would cover `chatColumn`. Nothing until Pi names its models.
 */
export function PiModelDropdown({ controls, modelProps, chatColumn }: { controls: PiModelControls; modelProps: PiCatalogProps; chatColumn?: HTMLElement | null }) {
  if (controls.models.length === 0) return null
  const current = controls.model ? piGatewayId(controls.model) : ""
  const select = (selector: string) => {
    const model = piModelFor(controls.models, selector)
    if (model) controls.onModel(model)
  }
  return (
    <ModelDropdown
      {...modelProps}
      pickModels={(catalog) => catalogOffering(catalog, new Set(controls.models.map(piGatewayId)))}
      selectedModel={current && modelProps.models ? selectorIdOf(modelProps.models, current) : current}
      onSelect={select}
      chatColumn={chatColumn}
    />
  )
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

const NO_BREAKDOWN_NOTE = "The harness reports the context total only, no tool breakdown"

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
 * With `context` the context part opens its breakdown (`ContextUsagePopover`); without it, a thread on another `harness` than Pi (Claude
 * Code reports a total only) notes so on the readout. With `activeAgents` and an agent window host the count opens the agents' rows.
 */
export function PiUsage({ stats, context, activeAgents, harness }: {
  stats: PiUsageStats | null
  context?: ContextBreakdown | null
  activeAgents?: readonly FactoryAgentRow[]
  /** The thread's harness; absent for a Pi session. */
  harness?: string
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
  const isTotalOnlyHarness = harness !== undefined && harness !== PI_HARNESS
  const activeCount = <span className="flex items-center gap-1"><LoaderCircle size={11} aria-hidden="true" className="animate-spin" />{active}</span>
  return (
    <span aria-label={label} className="flex shrink-0 items-center whitespace-nowrap px-3 text-xs tabular-nums text-ink-muted">
      {active > 0 && <>{openAgentWindow && activeAgents?.length
        ? <ActiveAgentsPopover agents={activeAgents} count={activeCount} openAgentWindow={openAgentWindow} />
        : activeCount}{usage && <Dot />}</>}
      {usage && (context
        ? <ContextUsagePopover breakdown={context} triggerContent={readout} triggerLabel={`Context breakdown, ${contextLabel}`} triggerClassName={tone} />
        : <span className={tone} title={isTotalOnlyHarness ? NO_BREAKDOWN_NOTE : undefined}>{readout}</span>)}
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

/** The tab top bar's places a Pi tab fills, where a chat's bar has its reasoning selector, model dropdown and context readout. */
export interface PiTopBarSlots {
  thinking: HTMLElement | null
  model: HTMLElement | null
  usage: HTMLElement | null
  brainstorm: HTMLElement | null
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
 * A Pi tab's controls in the tab's top bar, placed like a chat's: thinking, then the model, the context readout at the right.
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
    {slots.thinking && shown && createPortal(<>
      {shownHarnessChoice && <HarnessSelector choice={shownHarnessChoice} />}
      <PiThinkingSelector controls={shown} />
    </>, slots.thinking)}
    {slots.model && createPortal(<>
      {shown && <PiModelDropdown controls={shown} modelProps={modelProps} chatColumn={header?.column} />}
    </>, slots.model)}
    {slots.usage && header && createPortal(<PiUsage stats={header.controls.stats} context={header.controls.context} activeAgents={header.activeAgents} harness={header.harnessChoice?.harness} />, slots.usage)}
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

/** An agent thread's harness and the harnesses it may switch to. */
export interface HarnessChoice {
  harness: string
  harnesses: { id: string; label: string }[]
  onHarness: (harnessId: string) => void
}

/** What a side panel's bar shows: a Pi session's header (`PiSessionHeader`) or an agent thread's, which adds its harness choice. */
export interface PiPanelHeader {
  tone: StatusTone
  controls: PiModelControls & { stats: PiUsageStats | null; context?: ContextBreakdown | null }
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

/** The thread's harness as a pill; a started thread's lists only its own harness, which it cannot leave. */
export function HarnessSelector({ choice }: { choice: HarnessChoice }) {
  if (choice.harnesses.length === 0) return null
  const current = choice.harnesses.find((harness) => harness.id === choice.harness)
  const label = current?.label ?? choice.harness
  return <PopoverSelector
    triggerLabel={`Harness: ${label}`}
    triggerContent={<span className="text-xs">{label}</span>}
    label="Harness"
    categories={[{ key: "harnesses", label: "Harness", items: choice.harnesses }]}
    itemKey={(harness) => harness.id}
    isSelected={(harness) => harness.id === choice.harness}
    renderItem={(harness) => <span className="flex-1 truncate">{harness.label}</span>}
    onSelect={(harness) => choice.onHarness(harness.id)}
    placement="below"
    panelClassName="w-44"
  />
}

/**
 * The header of a session or thread in a side panel (a workbench chat), ordered like a chat's top bar: live dot, harness (a thread's,
 * when it has a choice), thinking, model, then the context readout and `actions`.
 */
export function PiPanelBar({ header, modelProps, actions }: { header: PiPanelHeader | null; modelProps: PiCatalogProps; actions?: ReactNode }) {
  const shown = header?.controls
  return (
    <div className="flex min-w-0 flex-1 items-center gap-1">
      {header && <span className="flex shrink-0 px-1"><StatusDot tone={header.tone} /></span>}
      {header?.harnessChoice && <HarnessSelector choice={header.harnessChoice} />}
      {shown && <PiThinkingSelector controls={shown} />}
      {shown && <PiModelDropdown controls={shown} modelProps={modelProps} />}
      <div className="ml-auto flex shrink-0 items-center">
        <PiUsage stats={header?.controls.stats ?? null} context={header?.controls.context} activeAgents={header?.activeAgents} harness={header?.harnessChoice?.harness} />
        {actions}
      </div>
    </div>
  )
}
