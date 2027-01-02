// The agents working for a thread, its subagents and its factory agents, as one list: behind a count in the top bar while some work, and behind the composer's cost.
"use client"

import { useMemo, useState, type ReactNode } from "react"
import type { ScoutState, State as TaskState } from "agent-factory/answers"
import { ChevronRight, LoaderCircle, Minus } from "lucide-react"
import { PillPopover, usePillPopover } from "@/components/ui/PillPopover"
import { SessionDot, type SessionState } from "@/components/ui/SessionDot"
import { useAgentWindow } from "@/features/factory/panel/agentWindow"
import { useThreadSubagents } from "./useThreadSubagents"
import { useFactoryRead } from "@/hooks/useFactoryRead"
import { FACTORY_VIEWS } from "@/lib/client"
import type { FactoryAgentRow, FactoryWaveListParts, FactoryWaveRow } from "@/lib/domain/factory"
import type { Subagent } from "@/lib/domain/threads"
import { baseName } from "@/lib/paths"
import { cn } from "@/lib/utils"
import { hasSubagentDetails, SubagentDetails } from "./ThreadSubagents"
import type { ThreadWork } from "./useThreadWork"

/** `waiting`: for a place to start, an answer, a review or a merge. */
type AgentState = "waiting" | "running" | "finished" | "failed" | "cancelled"
type AgentKind = "subagents" | "factory"

/** An agent as the list shows it, whoever started it. */
export interface ListedAgent {
  id: string
  kind: AgentKind
  state: AgentState
  title: string
  /** A factory agent's role; null for a subagent, which has none. */
  type: string | null
  /** The tier, or the model where there is none. */
  model: string | null
  startedAt: string
  /** What a press unfolds below the row. */
  details?: ReactNode
}

const KINDS: readonly AgentKind[] = ["subagents", "factory"]
const MARKS: Record<Exclude<AgentState, "cancelled">, { state: SessionState; label: string }> = {
  waiting: { state: "pending", label: "Waiting" },
  running: { state: "working", label: "Working" },
  finished: { state: "done", label: "Finished" },
  failed: { state: "needsYou", label: "Failed" },
}
const SUBAGENT_STATES: Record<Subagent["state"], AgentState> = {
  queued: "waiting", running: "running", completed: "finished", failed: "failed", cancelled: "cancelled",
}
/** The factory's words for an agent without a turn under way. */
type FactoryRestState = TaskState | ScoutState | "starting" | "interrupted" | "idle"
/** `idle` is not listed: an orchestrator whose tasks run or a reviewer between two rounds. */
const FACTORY_REST_STATES: Record<FactoryRestState, AgentState | null> = {
  starting: "waiting", queued: "waiting", running: "waiting", waiting_answer: "waiting", reviewing: "waiting", merging: "waiting",
  done: "finished", cancelled: "cancelled",
  failed: "failed", blocked: "failed", interrupted: "failed",
  idle: null,
}
const NO_ROWS: readonly FactoryAgentRow[] = []
const NO_FACTORY: FactoryAgents = { activeAgents: [], waves: [], agentOrigins: [] }

/** What the list needs of a thread's factory work. */
export type FactoryAgents = Pick<ThreadWork, "activeAgents" | "waves" | "agentOrigins">

const isPast = ({ state }: ListedAgent) => state === "finished" || state === "cancelled"

export function listedSubagents(threadId: string, subagents: readonly Subagent[]): ListedAgent[] {
  return subagents.map((subagent) => ({
    id: subagent.id,
    kind: "subagents",
    state: SUBAGENT_STATES[subagent.state],
    title: subagent.title,
    type: null,
    model: baseName(subagent.model).replace(/^claude-/, ""),
    startedAt: subagent.createdAt,
    details: hasSubagentDetails(subagent) ? <SubagentDetails threadId={threadId} subagent={subagent} /> : undefined,
  }))
}

/** Those at work from `active`, which is read more often, and the others of `recent`. One just ended stays at work until `recent` tells how it ended. */
export function listedFactoryAgents(active: readonly FactoryAgentRow[], recent: readonly FactoryAgentRow[], waves: readonly FactoryWaveRow[]): ListedAgent[] {
  const waveTitles = new Map(waves.map((wave) => [wave.id, wave.title]))
  const activeIds = new Set(active.map((agent) => agent.id))
  const others = recent.filter((agent) => !activeIds.has(agent.id))
  const listed = (agent: FactoryAgentRow, state: AgentState): ListedAgent => ({
    id: agent.id,
    kind: "factory",
    state,
    title: factoryAgentTitle(agent, waveTitles),
    type: agent.type,
    model: agent.agent && (agent.agent.tier ?? baseName(agent.agent.model)),
    startedAt: agent.started,
  })
  return [
    ...active.map((agent) => listed(agent, "running")),
    ...others.flatMap((agent) => {
      const state = agent.active ? "running" : FACTORY_REST_STATES[agent.status as FactoryRestState]
      return state ? [listed(agent, state)] : []
    }),
  ]
}

/** An agent of a whole wave or plan describes itself only by its state, so what it works on names it. */
function factoryAgentTitle({ type, wave, plan, description }: FactoryAgentRow, waveTitles: ReadonlyMap<string, string>): string {
  if (type === "orchestrator" || type === "reviewer") return waveTitles.get(wave ?? "") ?? description
  if (type === "architect" && plan !== null) return baseName(plan)
  return description
}

interface RecentFactoryAgents {
  rows: readonly FactoryAgentRow[]
  error: string | null
  isLoading: boolean
}

/** The last day's agents of up to three sessions: a thread's work is recorded under no more ids. */
function useRecentFactoryAgents([first, second, third]: readonly string[], active: readonly FactoryAgentRow[]): RecentFactoryAgents {
  const activeIds = new Set(active.map((agent) => agent.id))
  // One it holds as active has ended since: read at once how
  const isUrgent = ({ agents }: FactoryWaveListParts) => agents?.rows.some((agent) => agent.active && !activeIds.has(agent.id)) ?? false
  const readOf = (origin: string | undefined) => origin === undefined ? null : FACTORY_VIEWS.sessionWork.agents(origin)
  const firstRead = useFactoryRead(readOf(first), { isUrgent })
  const secondRead = useFactoryRead(readOf(second), { isUrgent })
  const thirdRead = useFactoryRead(readOf(third), { isUrgent })
  const firstRows = firstRead.answer?.agents?.rows ?? NO_ROWS
  const secondRows = secondRead.answer?.agents?.rows ?? NO_ROWS
  const thirdRows = thirdRead.answer?.agents?.rows ?? NO_ROWS
  const rows = useMemo(() => [...new Map([...firstRows, ...secondRows, ...thirdRows].map((row) => [row.id, row])).values()], [firstRows, secondRows, thirdRows])
  const isLoading = (origin: string | undefined, { answer, error }: typeof firstRead) => origin !== undefined && !answer && !error
  return {
    rows,
    error: firstRead.error ?? secondRead.error ?? thirdRead.error,
    isLoading: isLoading(first, firstRead) || isLoading(second, secondRead) || isLoading(third, thirdRead),
  }
}

interface ThreadAgentsProps {
  threadId: string
  factory?: FactoryAgents
}

const PANEL_CLASS = "w-max max-w-[min(40rem,calc(100vw-1rem))] max-h-[min(70vh,40rem,var(--panel-space))] overflow-y-auto p-1.5"

/** How many agents work; a press lists all of the thread's. Nothing while none works, unless the list is open. */
export function AgentsPopover({ threadId, factory = NO_FACTORY }: ThreadAgentsProps) {
  const popover = usePillPopover()
  const subagents = useThreadSubagents(threadId)
  const atWork = factory.activeAgents.length + subagents.filter(({ state }) => state === "running").length
  if (atWork === 0 && !popover.open) return null
  return (
    <PillPopover
      popover={popover}
      triggerLabel={`${atWork} agents working`}
      triggerContent={<span className="flex items-center gap-1">
        {atWork > 0 ? <LoaderCircle size={11} aria-hidden="true" className="animate-spin text-working" /> : <SessionDot state="done" />}
        {atWork}
      </span>}
      triggerClassName="h-6 pl-3 pr-1.5 text-xs tabular-nums text-ink-muted"
      label="Agents"
      placement="below"
      align="center"
      portal="trigger"
      panelClassName={PANEL_CLASS}
    >
      <AgentsPanel threadId={threadId} factory={factory} onLeave={popover.close} />
    </PillPopover>
  )
}

/** The composer's cost (`children`, read out as `label`): a press lists the thread's agents, if it has any. */
export function AgentsBehindCost({ threadId, factory = NO_FACTORY, label, children }: ThreadAgentsProps & { label: string; children: ReactNode }) {
  const popover = usePillPopover()
  const subagents = useThreadSubagents(threadId)
  const hasAgents = subagents.length > 0 || factory.activeAgents.length > 0 || factory.agentOrigins.length > 0
  if (!hasAgents) return children
  return (
    <PillPopover
      popover={popover}
      triggerLabel={`${label}, show agents`}
      triggerContent={children}
      triggerClassName="-mx-2 h-8 px-2"
      label="Agents"
      align="center"
      portal="trigger"
      anchor="[data-composer]"
      panelClassName={PANEL_CLASS}
    >
      <AgentsPanel threadId={threadId} factory={factory} onLeave={popover.close} />
    </PillPopover>
  )
}

/** Reads the ended factory agents, so it is mounted only while it shows. */
function AgentsPanel({ threadId, factory, onLeave }: { threadId: string; factory: FactoryAgents; onLeave: () => void }) {
  const subagents = useThreadSubagents(threadId)
  const openAgentWindow = useAgentWindow()
  const recent = useRecentFactoryAgents(factory.agentOrigins, factory.activeAgents)
  const agents = [...listedSubagents(threadId, subagents), ...listedFactoryAgents(factory.activeAgents, recent.rows, factory.waves)]
  const openFactoryAgent = openAgentWindow && ((id: string) => {
    onLeave()
    openAgentWindow(id)
  })
  const emptyNote = recent.isLoading ? "Loading…" : "No agents in the last 24 hours"
  return <>
    <AgentList agents={agents} onOpenFactoryAgent={openFactoryAgent} />
    {agents.length === 0 && !recent.error && <p className="px-2 py-1 font-mono text-xs text-ink-muted">{emptyNote}</p>}
    {recent.error && <p className="px-2 py-1 font-mono text-xs text-ink-muted">Ended factory agents could not be read: {recent.error}</p>}
  </>
}

/** Newest first per kind; the finished ones in one fold, which is open once nothing else is listed. */
export function AgentList({ agents, onOpenFactoryAgent }: { agents: readonly ListedAgent[]; onOpenFactoryAgent?: ((id: string) => void) | null }) {
  const [openId, setOpenId] = useState<string | null>(null)
  const [chosenFold, setChosenFold] = useState<boolean | null>(null)
  const newestFirst = agents.toSorted((left, right) => right.startedAt.localeCompare(left.startedAt))
  const current = newestFirst.filter((agent) => !isPast(agent))
  const past = newestFirst.filter(isPast)
  const isFoldOpen = chosenFold ?? current.length === 0

  const press = (agent: ListedAgent) => {
    if (agent.kind === "factory") return onOpenFactoryAgent ? () => onOpenFactoryAgent(agent.id) : undefined
    return agent.details === undefined ? undefined : () => setOpenId(openId === agent.id ? null : agent.id)
  }
  const groupsOf = (listed: readonly ListedAgent[]) => KINDS.map((kind) => {
    const ofKind = listed.filter((agent) => agent.kind === kind)
    return ofKind.length > 0 && (
      <section key={kind} aria-label={kind} className="col-span-full grid grid-cols-subgrid not-first:mt-1.5">
        <h3 className="col-span-full px-2 py-1 text-ink-faint">{kind}</h3>
        {ofKind.map((agent) => <AgentRow key={agent.id} agent={agent} isOpen={openId === agent.id} onPress={press(agent)} />)}
      </section>
    )
  })
  return (
    <div className="grid grid-cols-[auto_minmax(0,1fr)_auto_auto] gap-x-3.5 font-mono text-xs">
      {groupsOf(current)}
      {past.length > 0 && <>
        {current.length > 0 && <div className="col-span-full mx-2 my-1.5 h-px bg-divider" />}
        <button type="button" aria-expanded={isFoldOpen} onClick={() => setChosenFold(!isFoldOpen)}
          className="col-span-full flex items-center gap-3.5 rounded px-2 py-1 text-left text-ink-subtle hover:bg-hover pointer-coarse:min-h-11">
          <ChevronRight aria-hidden className={cn("h-3 w-3 transition-transform", isFoldOpen && "rotate-90")} />
          {past.length} finished
        </button>
        {isFoldOpen && groupsOf(past)}
      </>}
    </div>
  )
}

function AgentRow({ agent, isOpen, onPress }: { agent: ListedAgent; isOpen: boolean; onPress?: () => void }) {
  const { title, type, model, details } = agent
  return <>
    <button type="button" disabled={!onPress} aria-expanded={details === undefined ? undefined : isOpen} onClick={onPress}
      className="col-span-full grid grid-cols-subgrid items-center rounded px-2 py-1 text-left text-ink enabled:hover:bg-hover pointer-coarse:min-h-11">
      <AgentMark state={agent.state} />
      <span title={title} className={cn("truncate", isPast(agent) && "text-ink-muted")}>{title}</span>
      <span className="text-ink-subtle">{type}</span>
      <span className="whitespace-nowrap text-ink-subtle">{model}</span>
    </button>
    {isOpen && <div className="col-span-full max-w-[34rem] py-2 pl-8 pr-2 font-sans text-sm">{details}</div>}
  </>
}

function AgentMark({ state }: { state: AgentState }) {
  if (state !== "cancelled") return <SessionDot {...MARKS[state]} />
  return <span role="img" aria-label="Cancelled" title="Cancelled" className="inline-flex h-3 w-3 text-ink-faint"><Minus aria-hidden strokeWidth={3} className="h-full w-full" /></span>
}
