// The agents working for a thread, its subagents and its factory agents, as one list behind one count in the top bar.
"use client"

import { useMemo, useState, type ReactNode } from "react"
import type { ScoutState, State as TaskState } from "agent-factory/answers"
import { ChevronRight, LoaderCircle, Minus } from "lucide-react"
import { PillPopover, usePillPopover } from "@/components/ui/PillPopover"
import { SessionDot, type SessionState } from "@/components/ui/SessionDot"
import { useAgentWindow } from "@/features/factory/panel/agentWindow"
import { useFactoryRead } from "@/hooks/useFactoryRead"
import { FACTORY_VIEWS } from "@/lib/client"
import type { FactoryAgentRow, FactoryWaveListParts, FactoryWaveRow } from "@/lib/domain/factory"
import type { Subagent } from "@/lib/domain/threads"
import { baseName } from "@/lib/paths"
import { cn } from "@/lib/utils"
import { hasSubagentDetails, SubagentDetails, useThreadSubagents } from "./ThreadSubagents"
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

const isAtWork = ({ state }: ListedAgent) => state === "running"
const isWaiting = ({ state }: ListedAgent) => state === "waiting"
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

/** The last day's agents of up to three sessions: a thread's work is recorded under no more ids. None while not shown, as they age then. */
function useRecentFactoryAgents([first, second, third]: readonly string[], active: readonly FactoryAgentRow[], isShown: boolean): { rows: readonly FactoryAgentRow[]; error: string | null } {
  const activeIds = new Set(active.map((agent) => agent.id))
  // One it holds as active has ended since: read at once how
  const isUrgent = ({ agents }: FactoryWaveListParts) => agents?.rows.some((agent) => agent.active && !activeIds.has(agent.id)) ?? false
  const readOf = (origin: string | undefined) => origin === undefined ? null : FACTORY_VIEWS.sessionWork.agents(origin)
  const firstRead = useFactoryRead(readOf(first), { isShown, isUrgent })
  const secondRead = useFactoryRead(readOf(second), { isShown, isUrgent })
  const thirdRead = useFactoryRead(readOf(third), { isShown, isUrgent })
  const firstRows = firstRead.answer?.agents?.rows ?? NO_ROWS
  const secondRows = secondRead.answer?.agents?.rows ?? NO_ROWS
  const thirdRows = thirdRead.answer?.agents?.rows ?? NO_ROWS
  const rows = useMemo(() => [...new Map([...firstRows, ...secondRows, ...thirdRows].map((row) => [row.id, row])).values()], [firstRows, secondRows, thirdRows])
  return { rows: isShown ? rows : NO_ROWS, error: firstRead.error ?? secondRead.error ?? thirdRead.error }
}

/** How many agents work, else how many wait, else how many there were; a press lists them. Nothing for a thread without agents. */
export function AgentsPopover({ threadId, factory = NO_FACTORY }: { threadId: string; factory?: FactoryAgents }) {
  const popover = usePillPopover()
  const subagents = useThreadSubagents(threadId)
  const openAgentWindow = useAgentWindow()
  const areSomeAtWork = factory.activeAgents.length > 0 || subagents.some(({ state }) => state === "running")
  // While some work, the count needs no others
  const recent = useRecentFactoryAgents(factory.agentOrigins, factory.activeAgents, popover.open || !areSomeAtWork)
  const agents = [...listedSubagents(threadId, subagents), ...listedFactoryAgents(factory.activeAgents, recent.rows, factory.waves)]
  if (agents.length === 0) return null

  const count = agentCount(agents)
  const openFactoryAgent = openAgentWindow && ((id: string) => {
    popover.close()
    openAgentWindow(id)
  })
  return (
    <PillPopover
      popover={popover}
      triggerLabel={`${count.value} agents ${count.label}`}
      triggerContent={<span className="flex items-center gap-1">
        {count.mark}
        {count.value}
      </span>}
      triggerClassName="h-6 pl-3 pr-1.5 text-xs tabular-nums text-ink-muted"
      label="Agents"
      placement="below"
      align="center"
      portal="trigger"
      panelClassName="w-max max-w-[min(40rem,calc(100vw-1rem))] max-h-[min(70vh,40rem)] overflow-y-auto p-1.5"
    >
      <AgentList agents={agents} onOpenFactoryAgent={openFactoryAgent} />
      {recent.error && <p className="px-2 py-1 font-mono text-xs text-ink-muted">Ended factory agents could not be read: {recent.error}</p>}
    </PillPopover>
  )
}

function agentCount(agents: readonly ListedAgent[]): { value: number; label: string; mark: ReactNode } {
  const atWork = agents.filter(isAtWork).length
  if (atWork > 0) return { value: atWork, label: "working", mark: <LoaderCircle size={11} aria-hidden="true" className="animate-spin text-working" /> }
  const waiting = agents.filter(isWaiting).length
  if (waiting > 0) return { value: waiting, label: "waiting", mark: <SessionDot state="pending" /> }
  return { value: agents.length, label: "ended", mark: <SessionDot state="done" /> }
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
