// The factory's tree in the Pi tab's factory panel (./FactorySidebar): the `waves.list` tree's header line, the agents
// table, the decisions entry, then the tree's `Now`, `Plans` and `History` sections as one monospace grid (./factoryGrid).
// - Computes no row, mark, count or sum: the factory answers them; the Agents count is the sum of `agents.foot` counts,
//   the factory's definition (`agents.rows` is only a window)
// - An agent's line (task, orchestrator, reviewer, architect) opens its agent window by handle (./agentWindow, contract
//   agent-window); without a window host those lines are inert
"use client"

import { useMemo, useState } from "react"
import { ChevronRight } from "lucide-react"
import { Disclosure } from "@/components/ui/Disclosure"
import type { FactoryAgentTable, FactoryTree, FactoryTreeDetail, FactoryTreeMark, FactoryWave } from "@/lib/domain/factory"
import { cn } from "@/lib/utils"
import { useAgentWindow } from "./agentWindow"
import { AgentsTable } from "./AgentsTable"
import { GRID_GAP_CH, gridOfTree, type GridGroup, type GridLine, type GridWidths } from "./factoryGrid"
import { decisionAnswers, hasTreeRows, useSessionWaves, type FactoryDecision } from "./useSessionWaves"

/** Every agent the session ever ran: the foot covers them all, the rows only a window. */
function agentCount(agents: FactoryAgentTable): number {
  return agents.foot.reduce((total, foot) => total + foot.count, 0)
}

const RESTING = new Set(["merged", "cancelled"])

const MARKS: Record<Exclude<FactoryTreeMark, "working">, { glyph: string; className: string; label: string }> = {
  done: { glyph: "✓", className: "text-diff-added", label: "Done" },
  cancelled: { glyph: "✗", className: "text-ink-faint", label: "Cancelled" },
  attention: { glyph: "!", className: "text-warning", label: "Needs you" },
  question: { glyph: "?", className: "text-warning", label: "Open question" },
  waiting: { glyph: "○", className: "text-ink-faint", label: "Waiting" },
}

const MARK_WIDTH_CH = 1

/** A row's mark in a cell of one width: a turning ring while something works, else its glyph. */
function Mark({ mark }: { mark: FactoryTreeMark | null }) {
  if (mark === null) return <span style={{ width: `${MARK_WIDTH_CH}ch` }} className="shrink-0" />
  if (mark === "working") {
    return (
      <span role="img" aria-label="Working" style={{ width: `${MARK_WIDTH_CH}ch` }} className="flex shrink-0 justify-center">
        <span className="h-2 w-2 animate-spin rounded-full border border-ink-faint border-t-ink-muted motion-reduce:animate-none" />
      </span>
    )
  }
  const { glyph, className, label } = MARKS[mark]
  return <span role="img" aria-label={label} style={{ width: `${MARK_WIDTH_CH}ch` }} className={cn("shrink-0 text-center", className)}>{glyph}</span>
}

/** A cell `width` characters wide, `GRID_GAP_CH` after the previous one; none when its column is empty on every line. */
function Cell({ text, width, end = false, className }: { text: string; width: number; end?: boolean; className?: string }) {
  if (width === 0) return null
  return <span data-cell="" style={{ width: `${width}ch`, marginLeft: `${GRID_GAP_CH}ch` }} className={cn("shrink-0 whitespace-pre tabular-nums", end && "text-right", className)}>{text}</span>
}

const LINE = "flex h-5 w-full min-w-0 items-center rounded text-left"
const INTERACTIVE = "hover:bg-hover focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"
const WARNING_MARKS = new Set<FactoryTreeMark | null>(["attention", "question"])

/** One grid line's cells in the grid's column order; the description takes the room left and is cut first. */
function LineCells({ line, widths }: { line: GridLine; widths: GridWidths }) {
  const countWidth = widths.context + GRID_GAP_CH + widths.tier
  return (
    <>
      <span aria-hidden="true" style={{ width: `${widths.lead}ch` }} className="shrink-0 whitespace-pre text-ink-faint">{line.lead}</span>
      <Mark mark={line.mark} />
      <Cell text={line.time} width={widths.time} end className="text-ink-faint" />
      {line.count !== null ? (
        <Cell text={line.count} width={countWidth} className="text-ink-faint" />
      ) : (
        <>
          <Cell text={line.context} width={widths.context} end className="text-ink-faint" />
          <Cell text={line.tier} width={widths.tier} className="text-ink-faint" />
        </>
      )}
      <Cell text={line.type} width={widths.type} className="text-ink-muted" />
      <span data-cell="name" style={{ width: `${widths.name}ch`, marginLeft: `${GRID_GAP_CH}ch` }} className="shrink-0 truncate text-ink">{line.name}</span>
      <Cell text={line.prefix} width={widths.prefix} className="text-ink-muted" />
      <span style={{ marginLeft: `${GRID_GAP_CH}ch` }} className={cn("min-w-0 flex-1 truncate", line.kind === "why" ? "text-warning" : "text-ink-muted")}>{line.description}</span>
      <Cell text={line.cost} width={widths.cost} end className="text-warning" />
      <Cell text={line.status} width={widths.status} className={WARNING_MARKS.has(line.mark) ? "text-warning" : "text-ink-muted"} />
    </>
  )
}

/**
 * The agent handle a line's detail names (`<role>:<taskId>`, `orchestrator:<wave>`, `architect:<plan store>`, ...);
 * null for a task row whose wave task has not started.
 */
function agentHandle(waves: readonly FactoryWave[], detail: FactoryTreeDetail): string | null {
  if (detail.kind !== "task") return `${detail.kind}:${detail.id}`
  const task = waves.flatMap((wave) => wave.tasks).find((candidate) => candidate.id === detail.id)
  return task?.taskId ? `${task.role}:${task.taskId}` : null
}

const ROW = "h-auto py-0.5"

/**
 * What the tab's transcript knows of its factory cards (`factoryRulings`), and its jump to a notice's card.
 * `revealNotice` reveals the notice's turn in this tab's transcript, collapsed or not yet mounted.
 */
export interface SessionCards {
  notices: ReadonlySet<string>
  revealNotice: (key: string) => void
}

const NO_CARDS: SessionCards = { notices: new Set(), revealNotice: () => {} }

/** The session's decisions, each jumping to the card it answers when that card is in this transcript. */
function DecisionsEntry({ decisions, cards }: { decisions: readonly FactoryDecision[]; cards: SessionCards }) {
  return (
    <li>
      <Disclosure summary={<span className="min-w-0 flex-1">Decisions · {decisions.length}</span>} summaryClassName={ROW}>
        <ul aria-label="Decisions" className="ml-5 flex flex-col">
          {decisions.map((decision, index) => {
            const target = decisionAnswers(decision)
            return (
              <li key={`${decision.at}-${index}`} className="flex items-center py-0.5">
                {target && cards.notices.has(target) ? (
                  <button type="button" onClick={() => cards.revealNotice(target)} className="min-w-0 flex-1 truncate text-left text-ink-muted hover:text-ink focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ink-faint">{decision.card.title}</button>
                ) : (
                  <span className="min-w-0 flex-1 truncate text-ink-muted">{decision.card.title}</span>
                )}
              </li>
            )
          })}
        </ul>
      </Disclosure>
    </li>
  )
}

const SECTION = "flex w-full min-w-0 items-center gap-2 rounded py-0.5 text-left text-xs text-ink-muted"

/** A group's section line: its label and row count, `idle` for an empty `Now`; a toggle when the group has rows. */
function SectionLine({ group, onToggle }: { group: GridGroup; onToggle: () => void }) {
  const summary = `${group.label} · ${group.count > 0 ? group.count : "idle"}`
  if (group.open === null) return <div className={cn(SECTION, "pl-5")}>{summary}</div>
  return (
    <button type="button" aria-expanded={group.open} onClick={onToggle} className={cn(SECTION, "hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted")}>
      <ChevronRight aria-hidden className={cn("h-3 w-3 shrink-0 text-ink-faint transition-transform", group.open && "rotate-90")} />
      <span className="min-w-0 flex-1">{summary}</span>
    </button>
  )
}

const EMPTY_TREE: FactoryTree = {
  header: {
    active: 0,
    cost: null,
    perTask: { window: { kind: "all" }, plans: 0, tasks: 0, cost: null, allInCost: null, time: null, throughput: null },
  },
  now: [],
  plans: [],
  history: [],
  unknown: [],
}

/**
 * The factory work a Pi session declared: the factory's `tree` as one grid (`gridOfTree`).
 *
 * - Header line: active agents, session cost, per-task averages; it collapses everything below it, open while a wave
 *   is neither merged nor cancelled
 * - Below: the agents section, the `Decisions · <n>` entry, then the `Now`, `Plans`, `History` sections; a section
 *   line toggles its group's lines
 * - A line with rows opens or closes them; a started task, orchestrator, reviewer or architect line opens its agent window
 * - Renders nothing while all three groups and the decisions are empty
 */
export function SessionWaves({ tree, waves, decisions = null, agents = null, cards = NO_CARDS }: {
  tree: FactoryTree | null
  waves: readonly FactoryWave[]
  decisions?: readonly FactoryDecision[] | null
  agents?: FactoryAgentTable | null
  cards?: SessionCards
}) {
  const openAgentWindow = useAgentWindow()
  const [toggled, setToggled] = useState<ReadonlySet<string>>(() => new Set())
  const isActive = waves.some((wave) => !RESTING.has(wave.stage))
  const [isOpen, setIsOpen] = useState<boolean | null>(null)
  const grid = useMemo(() => gridOfTree(tree ?? EMPTY_TREE, toggled), [tree, toggled])
  const hasRows = !!tree && hasTreeRows(tree)
  const hasDecisions = !!decisions && decisions.length > 0
  if (!hasRows && !hasDecisions) return null
  const isExpanded = isOpen ?? isActive
  const toggle = (id: string) => setToggled((ids) => {
    const next = new Set(ids)
    if (!next.delete(id)) next.add(id)
    return next
  })
  const clickOf = (line: GridLine): (() => void) | null => {
    if (line.open !== null) return () => toggle(line.id)
    if (line.detail === null || openAgentWindow === null) return null
    const handle = agentHandle(waves, line.detail)
    return handle === null ? null : () => openAgentWindow(handle)
  }
  return (
    <section aria-label="Waves" className="flex min-w-0 flex-col text-xs">
      <button type="button" aria-label="Factory" aria-expanded={isExpanded} onClick={() => setIsOpen(!isExpanded)} className={cn(LINE, "font-mono", INTERACTIVE)}>
        <LineCells line={grid.header} widths={grid.widths} />
      </button>
      {isExpanded && (
        <>
          {agents && agents.rows.length > 0 && (
            <Disclosure summary={<span className="min-w-0 flex-1">Agents · {agentCount(agents)}</span>} summaryClassName={ROW}>
              <AgentsTable agents={agents} />
            </Disclosure>
          )}
          {hasDecisions && <ul className="flex flex-col"><DecisionsEntry decisions={decisions} cards={cards} /></ul>}
          {tree && grid.groups.map((group) => (
            <div key={group.group}>
              <SectionLine group={group} onToggle={() => toggle(group.group)} />
              {group.lines.length > 0 && (
                <ul aria-label={group.label} className="flex flex-col font-mono">
                  {group.lines.map((line) => {
                    const onClick = clickOf(line)
                    return (
                      <li key={line.id} data-kind={line.kind}>
                        {onClick ? (
                          <button type="button" aria-expanded={line.open ?? undefined} onClick={onClick} className={cn(LINE, INTERACTIVE)}><LineCells line={line} widths={grid.widths} /></button>
                        ) : (
                          <div className={LINE}><LineCells line={line} widths={grid.widths} /></div>
                        )}
                      </li>
                    )
                  })}
                </ul>
              )}
            </div>
          ))}
        </>
      )}
    </section>
  )
}

/** The waves of session `sessionId`, read and shown. */
export function SessionWavesPanel({ sessionId, cards }: { sessionId: string; cards?: SessionCards }) {
  const { tree, waves, decisions, agents } = useSessionWaves(sessionId)
  return <SessionWaves tree={tree} waves={waves} decisions={decisions} agents={agents} cards={cards} />
}
