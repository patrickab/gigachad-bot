// The work below an open plan, drawn as a tree with guides: its goals, their tasks and the agents on them.
// A goal that is done starts closed unless it holds the entry whose page is open.
"use client"

import { useEffect, useRef, useState, type ReactNode } from "react"
import {
  ROOT_PLACEMENT, TREE_LABEL_TEXT, TREE_LINE_HEIGHT_PX, TREE_META_TEXT, TREE_ROW, TreeChevron, TreeLead, TreeMark, childPlacement, textStartPx,
  type Placement,
} from "@/components/ui/TreeGuides"
import { StatusDot, type StatusTone } from "@/components/ui/StatusDot"
import { useNowMs } from "@/hooks/useNowMs"
import { cn } from "@/lib/utils"
import type { WorkGraph, WorkNode } from "agent-factory/answers"
import { useAgentWindow } from "./agentWindow"
import type { Goal } from "./planGoals"
import { cardSummary, nodeLook, progressLabel, runningTime, shortTitle, type NodeFacts, type Progress, type StateLook, type StateTone, type WorkAgent } from "./planGraph/planGraphModel"
import { StateDot } from "./planGraph/StateDot"

/** What the rows read of the repository's work. */
export interface TreeWork {
  work: WorkGraph
  nodeById: ReadonlyMap<string, WorkNode>
  factsById: ReadonlyMap<string, NodeFacts>
}

const NOW_TICK_MS = 1_000
const TALL_LINE_PX = 26
const TIER_PX = 36
// As wide as "25/25" at 11 px
const COUNT_PX = 36
const MONO = "font-mono tabular-nums"
const AGENT_AT_WORK: StateLook = { label: "Running", tone: "running" }
const AGENT_DONE: StateLook = { label: "Finished", tone: "done" }

type LiveTone = "running" | "review" | "merging"
const LANDING_MARK = { ringClass: "border-t-warning", dotTone: "landing" } as const
const LIVE_MARKS: Record<LiveTone, { ringClass: string; dotTone: StatusTone }> = {
  running: { ringClass: "border-t-working", dotTone: "active" }, review: LANDING_MARK, merging: LANDING_MARK,
}
const isLive = (tone: StateTone): tone is LiveTone => tone in LIVE_MARKS
const formatClock = (ms: number) => new Date(ms).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })

const doneShareOf = (progress: Progress | null | undefined) => (progress ? progress.done / progress.total : 0)

/** Live work turns as a ring, or with a `doneShare` shows it as the progress dot. */
function LookMark({ tone, doneShare }: { tone: StateTone; doneShare?: number }) {
  if (!isLive(tone)) return <StateDot tone={tone} className="scale-[0.8]" />
  const { ringClass, dotTone } = LIVE_MARKS[tone]
  if (doneShare !== undefined) return <StatusDot tone={dotTone} share={doneShare} />
  return <span className={cn("h-2 w-2 animate-spin rounded-full border border-ink-faint motion-reduce:animate-none", ringClass)} />
}

function TreeEntry({ placement, look, doneShare, hasChildrenShown = false, chevron, isTall = false, partId, note = null, children }: {
  placement: Placement
  /** Null for the line that closes a branch. */
  look: StateLook | null
  doneShare?: number
  hasChildrenShown?: boolean
  chevron?: ReactNode
  isTall?: boolean
  /** Marks the row of a goal or task with its id. */
  partId?: string
  /** A second line below the text. */
  note?: string | null
  children: ReactNode
}) {
  const lineHeight = isTall ? TALL_LINE_PX : TREE_LINE_HEIGHT_PX
  const mark = look !== null && (
    <TreeMark depth={placement.depth} lineHeight={lineHeight} label={look.label}><LookMark tone={look.tone} doneShare={doneShare} /></TreeMark>
  )
  return (
    <div data-part={partId} className={TREE_ROW}>
      <TreeLead placement={placement} mark={mark} hasChildrenShown={hasChildrenShown} chevron={chevron} lineHeight={lineHeight} />
      <div style={{ paddingLeft: textStartPx(placement.depth + (isTall ? 2 : 1)) }} className="min-w-0 pr-1">
        <div style={{ height: lineHeight }} className="flex min-w-0 items-center gap-1.5">{children}</div>
        {note !== null && <p title={note} className="truncate pb-1 text-[10px] text-ink-subtle">{note}</p>}
      </div>
    </div>
  )
}

function TaskCount({ progress }: { progress: Progress | null | undefined }) {
  return <span style={{ width: COUNT_PX }} className={cn(MONO, "shrink-0 text-[11px] text-ink-muted")}>{progress && progressLabel(progress)}</span>
}

const inStartOrder = (agents: readonly WorkAgent[]) => agents.toSorted((first, second) => first.startedAtMs - second.startedAtMs)

function AgentRow({ agent, placement }: { agent: WorkAgent; placement: Placement }) {
  const openAgentWindow = useAgentWindow()
  const label = (
    <span className={cn(MONO, "flex min-w-0 items-center text-[10px] text-ink-faint")}>
      <span className="shrink-0 truncate" style={{ width: TIER_PX }}>{agent.tier ?? ""}</span>
      <span className="min-w-0 truncate">{agent.role}</span>
    </span>
  )
  return (
    <TreeEntry placement={placement} look={agent.endedAtMs === null ? AGENT_AT_WORK : AGENT_DONE}>
      {openAgentWindow ? <button type="button" onClick={() => openAgentWindow(agent.handle)} className="min-w-0 text-left hover:underline">{label}</button> : label}
    </TreeEntry>
  )
}

const CONVENTIONAL_TITLE = /^(\w+)(?:\(([^)]+)\))?!?:\s+(.*)$/

/** A conventional commit title as its scope, else its type, and the rest. */
function titleParts(title: string): { tag: string | null; text: string } {
  const match = CONVENTIONAL_TITLE.exec(title)
  return match === null ? { tag: null, text: title } : { tag: match[2] ?? match[1], text: match[3] }
}

function TitleButton({ title, isShown, onOpen, className }: { title: string; isShown: boolean; onOpen: () => void; className?: string }) {
  return (
    <button type="button" title={title} aria-current={isShown || undefined} onClick={onOpen}
      className={cn("min-w-0 truncate text-left hover:text-ink hover:underline", isShown && "text-ink", className)}>
      {title}
    </button>
  )
}

interface SharedRowProps {
  treeWork: TreeWork
  /** The entry whose page is open. */
  selectedId: string | null
  onOpenItem: (id: string, title: string) => void
}

function TaskRows({ task, placement, treeWork: { factsById }, selectedId, onOpenItem }: SharedRowProps & { task: WorkNode; placement: Placement }) {
  const look = nodeLook(task, factsById)
  const facts = factsById.get(task.id)
  const agents = inStartOrder(facts?.agents ?? [])
  return (
    <>
      <TreeEntry partId={task.id} placement={placement} look={look} hasChildrenShown={agents.length > 0}>
        {facts?.commit && <span className={cn(MONO, "shrink-0 text-[9px] text-ink-faint")}>{facts.commit.hash}</span>}
        <TitleButton title={task.title} isShown={task.id === selectedId} onOpen={() => onOpenItem(task.id, shortTitle(task))}
          className={cn(TREE_LABEL_TEXT, isLive(look.tone) ? "text-ink" : "text-ink-muted")} />
      </TreeEntry>
      {agents.map((agent, index) => <AgentRow key={agent.handle} agent={agent} placement={childPlacement(placement, index === agents.length - 1)} />)}
    </>
  )
}

function GoalRows({ goal, waveIds, placement, treeWork, selectedId, onOpenItem }: SharedRowProps & {
  goal: Goal
  /** The waves whose tasks and agents stand below this goal. */
  waveIds: readonly string[]
  placement: Placement
}) {
  const { work, nodeById, factsById } = treeWork
  const { id, look, wave, specification } = goal
  const [openOverride, setOpenOverride] = useState<boolean | null>(null)
  const tasks = work.nodes.filter(({ parent }) => parent !== null && waveIds.includes(parent))
  const agents = inStartOrder(waveIds.flatMap((waveId) => factsById.get(waveId)?.agents ?? []))
  const isFocused = id === selectedId || tasks.some((task) => task.id === selectedId)
  const isOpen = openOverride ?? (isFocused || look.tone !== "done")
  const childCount = agents.length + tasks.length
  const childAt = (index: number) => childPlacement(placement, index === childCount - 1)
  const progress = wave && factsById.get(wave.id)?.progress
  const openPointCount = specification?.openPointCount ?? 0
  const { tag, text } = titleParts(specification?.specification.title ?? wave?.title ?? "")
  const chevron = childCount > 0 && (
    <button type="button" aria-expanded={isOpen} aria-label={`Tasks of ${text}`} onClick={() => setOpenOverride(!isOpen)} className="flex h-full w-full items-center justify-end">
      <TreeChevron isOpen={isOpen} />
    </button>
  )
  return (
    <>
      <TreeEntry isTall partId={id} placement={placement} look={look} doneShare={doneShareOf(progress)} hasChildrenShown={isOpen && childCount > 0}
        note={wave && cardSummary(wave, factsById, nodeById).detail} chevron={chevron}>
        <TaskCount progress={progress} />
        {tag !== null && <span className={cn(MONO, "shrink-0 rounded bg-hover px-1 text-[9px] leading-[14px] text-ink-faint")}>{tag}</span>}
        <TitleButton title={text} isShown={id === selectedId} onOpen={() => onOpenItem(id, goal.title)} className="text-[13px] font-medium text-ink-muted" />
        {openPointCount > 0 && <span className={cn(TREE_META_TEXT, "ml-auto shrink-0 text-ink-faint")}>{openPointCount} open</span>}
      </TreeEntry>
      {isOpen && agents.map((agent, index) => <AgentRow key={agent.handle} agent={agent} placement={childAt(index)} />)}
      {isOpen && tasks.map((task, index) => (
        <TaskRows key={task.id} task={task} placement={childAt(agents.length + index)} treeWork={treeWork} selectedId={selectedId} onOpenItem={onOpenItem} />
      ))}
    </>
  )
}

/** As the work went: what merged by its end, then the rest by its start. */
function inMergeOrder(goals: readonly Goal[], factsById: TreeWork["factsById"]): Goal[] {
  const timeOf = ({ look, wave }: Goal) => {
    const facts = factsById.get(wave?.id ?? "")
    return (look.tone === "done" ? facts?.endedAtMs : facts?.startedAtMs) ?? Number.MAX_SAFE_INTEGER
  }
  const isUnmerged = ({ look }: Goal) => Number(look.tone !== "done")
  return goals.toSorted((first, second) => isUnmerged(first) - isUnmerged(second) || timeOf(first) - timeOf(second))
}

/** The goal each wave's tasks stand below: the first of those it serves. */
function goalIdByWave(goals: readonly Goal[]): Map<string, string> {
  const goalIds = new Map<string, string>()
  for (const { id, ids } of goals) {
    for (const waveId of ids) if (!goalIds.has(waveId)) goalIds.set(waveId, id)
  }
  return goalIds
}

/** `unloadedPart` stands in for the goals of an ended plan until they are read. */
export function PlanTree({ node, look, goals, title, chevron, unloadedPart, treeWork, selectedId, onOpenItem }: SharedRowProps & {
  /** The plan's; null while nothing worked on it. */
  node: WorkNode | null
  look: StateLook
  goals: readonly Goal[]
  title: string
  /** Closes the tree. */
  chevron: ReactNode
  unloadedPart?: ReactNode
}) {
  const facts = treeWork.factsById.get(node?.id ?? "")
  const startedAtMs = facts?.startedAtMs ?? null
  const isUnderWay = startedAtMs !== null && look.tone !== "done" && look.tone !== "quiet"
  const nowMs = useNowMs(NOW_TICK_MS, isUnderWay)
  const agents = inStartOrder(facts?.agents ?? [])
  const shownGoals = unloadedPart ? [] : inMergeOrder(goals, treeWork.factsById)
  const goalIdOf = goalIdByWave(shownGoals)
  const landing = facts?.commit ?? null
  const childCount = agents.length + shownGoals.length + (landing ? 1 : 0)
  const childAt = (index: number) => childPlacement(ROOT_PLACEMENT, index === childCount - 1)
  const box = useRef<HTMLDivElement>(null)
  const broughtIntoSight = useRef<string | null>(null)
  // Again with every answer until the row is there: an ended plan's goals load after it opened
  useEffect(() => {
    if (selectedId === null || broughtIntoSight.current === selectedId) return
    const row = box.current?.querySelector(`[data-part="${CSS.escape(selectedId)}"]`)
    if (!row) return
    broughtIntoSight.current = selectedId
    row.scrollIntoView({ block: "nearest" })
  }, [selectedId, treeWork])
  return (
    <div ref={box} aria-label={`Work of ${title}`} role="group" className="min-w-0 pb-2">
      <TreeEntry isTall placement={ROOT_PLACEMENT} look={look} doneShare={doneShareOf(facts?.progress)} hasChildrenShown={childCount > 0} chevron={chevron}>
        <TaskCount progress={facts?.progress} />
        {node && startedAtMs !== null && (
          <span className={cn(MONO, "truncate text-[9px] text-ink-faint")}>{[formatClock(startedAtMs), runningTime(node, facts, nowMs)].filter(Boolean).join(" · ")}</span>
        )}
      </TreeEntry>
      {unloadedPart && <div style={{ paddingLeft: textStartPx(2) }}>{unloadedPart}</div>}
      {agents.map((agent, index) => <AgentRow key={agent.handle} agent={agent} placement={childAt(index)} />)}
      {shownGoals.map((goal, index) => (
        <GoalRows key={goal.id} goal={goal} waveIds={goal.ids.filter((id) => goalIdOf.get(id) === goal.id)} placement={childAt(agents.length + index)}
          treeWork={treeWork} selectedId={selectedId} onOpenItem={onOpenItem} />
      ))}
      {landing && (
        <TreeEntry placement={childAt(childCount - 1)} look={null}>
          <span className={cn(MONO, "shrink-0 text-[9px] text-ink-faint")}>{landing.hash}</span>
          <span className={cn(TREE_LABEL_TEXT, "text-ink-muted")}>{landing.title}</span>
        </TreeEntry>
      )}
    </div>
  )
}
