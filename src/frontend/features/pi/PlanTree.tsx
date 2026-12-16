// A plan card's tree (contract plan-tree-model): the plan row, its specification and minors branches, their tasks and
// agents, each agent with a timeline bar on the plan's time axis.
// - Computes only offsets on the plan's axis (`tree.summary.span`, to now while the plan runs) and durations to now
// - Every row shares one column grid, so agent columns align at any depth; the timeline column's pixel position is
//   known from the fixed columns, which places the now line and the hover crosshair in one overlay over all rows
// - A header row names the four figure columns once (input (cached), input (uncached), output, cost); agent, branch and
//   plan rows show only values in fixed-width, right-aligned cells under it, units (M, k, $) in the value; an absent figure shows "–"
// - A plan's or branch's task count (`8/9`) is its own unnamed column before the figures; its start and duration are a second
//   line of the row, where the tree guides run on through both lines and branch from the first
// - The tree scrolls horizontally below its minimum width; the title area shrinks first
// - Agent rows carry no name: the task row above names the work, the row's tooltip keeps the agent's title
// - An agent row opens its floating agent window by handle (./agentWindow, contract agent-window); without a window
//   host the rows are inert
// - Status marks and colours are its own; formatting is shared (./subagents)
"use client"

import { useState, type CSSProperties, type PointerEvent, type ReactNode } from "react"
import { ChevronRight } from "lucide-react"
import type { GraphCommit } from "agent-factory/answers"
import type { BrainstormSpecification } from "@/lib/domain/brainstorm"
import { useNowMs } from "@/hooks/useNowMs"
import { cn } from "@/lib/utils"
import { useAgentWindow } from "./agentWindow"
import type { PlanTree as PlanTreeModel, PlanTreeAgent, PlanTreeBranch, PlanTreeSummary, PlanTreeTask, TreeSpan, TreeStatus, TreeTokens } from "./planTree"
import { formatCost, formatDuration, formatTokens } from "./subagents"

const NOW_TICK_MS = 1_000
const ROW_HEIGHT_PX = 20
const INDENT_PX = 12
const FIRST_LINE_MIDDLE_PX = ROW_HEIGHT_PX / 2
/** Task agents sit deepest: plan 0, branch 1, task 2, agent 3. */
const MAX_DEPTH = 3
/** The deepest mark plus a chevron's room. */
const LEAD_PX = (MAX_DEPTH + 2) * INDENT_PX
const TIER_PX = 36
const ROLE_PX = 76
const TASKS_PX = 44
const TIMELINE_MIN_PX = 48
/** The figure columns, in order; a header wraps at its space, so a token column is as wide as "(uncached)". */
const FIGURE_COLUMNS = [
  { key: "cached", header: "input (cached)", chars: 10 },
  { key: "uncached", header: "input (uncached)", chars: 10 },
  { key: "output", header: "output", chars: 10 },
  { key: "cost", header: "cost", chars: 8 },
] as const
/** Advance of one character of the 9 px monospace figure text (0.6 em). */
const FIGURE_CHAR_PX = 5.4
const FIGURES_PX = Math.ceil(FIGURE_COLUMNS.reduce((sum, { chars }) => sum + chars, 0) * FIGURE_CHAR_PX) + 4
const ABSENT_FIGURE = "–"
/** Room between the timeline cell's edges and its axis. */
const TIMELINE_INSET_PX = 6
const TIMELINE_LEFT_PX = LEAD_PX + TIER_PX + ROLE_PX + TIMELINE_INSET_PX
const TIMELINE_RIGHT_PX = TASKS_PX + FIGURES_PX + TIMELINE_INSET_PX
const GRID_COLUMNS = `${LEAD_PX}px ${TIER_PX}px ${ROLE_PX}px minmax(${TIMELINE_MIN_PX}px, 1fr) ${TASKS_PX}px ${FIGURES_PX}px`
const MIN_TREE_WIDTH_PX = LEAD_PX + TIER_PX + ROLE_PX + TIMELINE_MIN_PX + TASKS_PX + FIGURES_PX
/** Grid lines of the title cell on plan and branch rows: from the tier column up to the task count. */
const TITLE_COLUMNS = "2 / 5"
/** From the tier column through the figures: a row with neither task count nor figures. */
const WIDE_COLUMNS = "2 / 7"
/** From the tier column through the task count: the second line under the title and the count. */
const SECOND_LINE_COLUMNS = "2 / 6"
const TASKS_COLUMN = 5
const FIGURES_COLUMN = 6

const MONO = "font-mono tabular-nums"
const FIGURE_TEXT = cn(MONO, "text-[9px] text-ink-muted")

/** Epoch ms where the plan's axis starts and ends. */
interface TimeAxis { startMs: number; endMs: number }

/** Where a row sits in the tree: its depth, whether it is its parent's last child, and which guides of the levels above run on. */
interface Placement { depth: number; isLast: boolean; continues: readonly boolean[] }

const ROOT: Placement = { depth: 0, isLast: true, continues: [] }

function childPlacement(parent: Placement, isLast: boolean): Placement {
  const continues = parent.depth === 0 ? [] : [...parent.continues, !parent.isLast]
  return { depth: parent.depth + 1, isLast, continues }
}

function axisOf(span: TreeSpan | null, isPlanRunning: boolean, nowMs: number): TimeAxis | null {
  if (span === null) return null
  const endMs = isPlanRunning ? nowMs : (span.endedMs ?? nowMs)
  return { startMs: span.startedMs, endMs }
}

/** `ms` as a percentage of the axis, clamped to it. */
function axisPercent(axis: TimeAxis, ms: number): number {
  const lengthMs = Math.max(1, axis.endMs - axis.startMs)
  const percent = ((ms - axis.startMs) / lengthMs) * 100
  return Math.min(100, Math.max(0, percent))
}

function formatClock(ms: number): string {
  return new Date(ms).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
}

function tokensTooltip(tokens: TreeTokens | null): string {
  if (tokens === null) return "Tokens unknown"
  const kind = (label: string, count: number | null) => `${label}: ${count === null ? "unknown" : count.toLocaleString()}`
  return [
    kind("Uncached input", tokens.input),
    kind("Cache read", tokens.cacheRead),
    kind("Cache write", tokens.cacheWrite),
    kind("Output", tokens.output),
  ].join("\n")
}

const STATUS_MARKS: Record<Exclude<TreeStatus, "running">, { glyph: string; className: string; label: string }> = {
  done: { glyph: "✓", className: "text-diff-added", label: "Done" },
  cancelled: { glyph: "✗", className: "text-ink-faint", label: "Cancelled" },
  blocked: { glyph: "!", className: "text-warning", label: "Blocked" },
  waiting: { glyph: "○", className: "text-ink-faint", label: "Waiting" },
}

/** A row's status mark: a turning ring while running, else its glyph. */
function StatusMark({ status, style }: { status: TreeStatus; style: CSSProperties }) {
  const cell = "absolute top-0 flex items-center justify-center text-[10px]"
  if (status === "running") {
    return (
      <span role="img" aria-label="Running" style={{ ...style, height: ROW_HEIGHT_PX }} className={cell}>
        <span className="h-2 w-2 animate-spin rounded-full border border-ink-faint border-t-ink-muted motion-reduce:animate-none" />
      </span>
    )
  }
  const { glyph, className, label } = STATUS_MARKS[status]
  return <span role="img" aria-label={label} style={{ ...style, height: ROW_HEIGHT_PX }} className={cn(cell, className)}>{glyph}</span>
}

const GUIDE = "absolute bg-ink-faint"

/** The lead cell: 1 px guides to the parent, the status mark at the row's depth, and an optional chevron after it; marks and branches sit on the row's first line, guides run through all its lines. */
function Lead({ placement, status, hasChildrenShown = false, chevron }: {
  placement: Placement
  status: TreeStatus | null
  hasChildrenShown?: boolean
  chevron?: ReactNode
}) {
  const { depth, isLast, continues } = placement
  const guideX = (level: number) => level * INDENT_PX + INDENT_PX / 2
  const elbowLevel = depth - 1
  return (
    <span className="relative h-full">
      {continues.map((runsOn, level) => runsOn && <span key={level} className={cn(GUIDE, "top-0 h-full w-px")} style={{ left: guideX(level) }} />)}
      {depth > 0 && (
        <>
          <span className={cn(GUIDE, "top-0 w-px")} style={{ left: guideX(elbowLevel), height: isLast ? FIRST_LINE_MIDDLE_PX : "100%" }} />
          <span className={cn(GUIDE, "h-px")} style={{ left: guideX(elbowLevel), top: FIRST_LINE_MIDDLE_PX, width: INDENT_PX / 2 }} />
        </>
      )}
      {hasChildrenShown && <span className={cn(GUIDE, "bottom-0 w-px")} style={{ left: guideX(depth), top: FIRST_LINE_MIDDLE_PX }} />}
      {status !== null && <StatusMark status={status} style={{ left: depth * INDENT_PX, width: INDENT_PX }} />}
      {chevron && <span className="absolute top-0 flex items-center" style={{ left: (depth + 1) * INDENT_PX, height: ROW_HEIGHT_PX }}>{chevron}</span>}
    </span>
  )
}

const figureText = (value: number | null | undefined, format: (known: number) => string) =>
  value === null || value === undefined ? ABSENT_FIGURE : format(value)

/** Cache read plus cache write; null when either is unknown. */
function cachedTokens(tokens: TreeTokens | null): number | null {
  if (tokens === null || tokens.cacheRead === null || tokens.cacheWrite === null) return null
  return tokens.cacheRead + tokens.cacheWrite
}

/** A figure in its column's fixed-width, right-aligned cell, so it lines up with the same cell of the other rows. */
function FigureSlot({ column, children }: { column: (typeof FIGURE_COLUMNS)[number]; children: ReactNode }) {
  return <span data-column={column.key} className="inline-block text-right" style={{ width: `${column.chars}ch` }}>{children}</span>
}

/** A row's four values, in the columns the header names. */
function FigureValues({ tokens, cost }: { tokens: TreeTokens | null; cost: number | null }) {
  const texts = {
    cached: figureText(cachedTokens(tokens), formatTokens),
    uncached: figureText(tokens?.input, formatTokens),
    output: figureText(tokens?.output, formatTokens),
    cost: figureText(cost, formatCost),
  }
  return (
    <span data-cell="figures" className={cn(FIGURE_TEXT, "flex justify-end overflow-hidden whitespace-pre pr-1")}>
      {FIGURE_COLUMNS.map((column) => <FigureSlot key={column.key} column={column}>{texts[column.key]}</FigureSlot>)}
    </span>
  )
}

/** The card's one header: names the figure columns, aligned with their values. */
function FigureHeader() {
  return (
    <div style={{ gridTemplateColumns: GRID_COLUMNS, height: ROW_HEIGHT_PX }} className="grid w-full items-end">
      <span data-cell="figure-header" style={{ gridColumn: FIGURES_COLUMN }} className={cn(FIGURE_TEXT, "flex justify-end pr-1 leading-[10px] text-ink-faint")}>
        {FIGURE_COLUMNS.map((column) => <FigureSlot key={column.key} column={column}>{column.header}</FigureSlot>)}
      </span>
    </div>
  )
}

const ROW = "grid w-full items-center text-left [&>:first-child]:row-span-2 hover:bg-hover focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"

/** One row of the shared grid; a button when it has an action. */
function RowFrame({ onClick, expanded, title, agentHandle, isTall = false, secondLine, children }: {
  onClick?: () => void
  expanded?: boolean
  title?: string
  /** Marks an agent's row with its handle. */
  agentHandle?: string
  /** Grows with its content instead of the fixed row height (a plan row holding editors). */
  isTall?: boolean
  /** A second line under the first, spanning the grid's `SECOND_LINE_COLUMNS`; the lead cell runs through both. */
  secondLine?: ReactNode
  children: ReactNode
}) {
  const lineCount = secondLine === undefined ? 1 : 2
  const style: CSSProperties = { gridTemplateColumns: GRID_COLUMNS, [isTall ? "minHeight" : "height"]: ROW_HEIGHT_PX * lineCount }
  if (secondLine !== undefined) style.gridTemplateRows = `${isTall ? `minmax(${ROW_HEIGHT_PX}px, auto)` : `${ROW_HEIGHT_PX}px`} ${ROW_HEIGHT_PX}px`
  const cells = <>{children}{secondLine}</>
  if (onClick === undefined) return <div title={title} data-agent={agentHandle} style={style} className={ROW}>{cells}</div>
  return (
    <button type="button" title={title} data-agent={agentHandle} aria-expanded={expanded} onClick={onClick} style={style} className={ROW}>
      {cells}
    </button>
  )
}

/** An agent's bar on a faint track: placed by its span on the axis; a running bar reaches now with a live end. */
function TimelineBar({ span, axis, nowMs }: { span: TreeSpan | null; axis: TimeAxis | null; nowMs: number }) {
  const isRunning = span !== null && span.endedMs === null
  const startPercent = span && axis ? axisPercent(axis, span.startedMs) : null
  const endPercent = span && axis ? axisPercent(axis, span.endedMs ?? nowMs) : null
  return (
    <span className="relative h-full" style={{ marginInline: TIMELINE_INSET_PX }}>
      <span className="absolute inset-x-0 top-1/2 h-px -translate-y-1/2 bg-ink-faint/40" />
      {startPercent !== null && endPercent !== null && (
        <span
          data-bar=""
          className={cn("absolute top-1/2 h-1 -translate-y-1/2 rounded-full", isRunning ? "bg-ink" : "bg-ink-muted")}
          style={{ left: `${startPercent}%`, width: `${endPercent - startPercent}%`, minWidth: 1 }}
        >
          {isRunning && <span role="img" aria-label="Live" className="absolute -right-0.5 top-1/2 h-1.5 w-1.5 -translate-y-1/2 animate-pulse rounded-full bg-ink motion-reduce:animate-none" />}
        </span>
      )}
    </span>
  )
}

function AgentRow({ agent, placement, axis, nowMs }: { agent: PlanTreeAgent; placement: Placement; axis: TimeAxis | null; nowMs: number }) {
  const openAgentWindow = useAgentWindow()
  const onClick = openAgentWindow === null ? undefined : () => openAgentWindow(agent.handle)
  return (
    <RowFrame onClick={onClick} agentHandle={agent.handle} title={[agent.name, tokensTooltip(agent.tokens)].filter(Boolean).join("\n")}>
      <Lead placement={placement} status={agent.status} />
      <span className={cn(MONO, "truncate pl-1 text-[10px] text-ink-faint")}>{agent.tier ?? ""}</span>
      <span className={cn(MONO, "truncate text-[10px] text-ink-faint")}>{agent.role}</span>
      <TimelineBar span={agent.span} axis={axis} nowMs={nowMs} />
      <FigureValues tokens={agent.tokens} cost={agent.cost} />
    </RowFrame>
  )
}

/** A plan's or branch's tasks done/total: its own unnamed column before the figures. */
function TaskCount({ summary }: { summary: PlanTreeSummary }) {
  return <span data-cell="task-count" style={{ gridColumn: TASKS_COLUMN }} className={cn(MONO, "text-right text-[10px] text-ink")}>{summary.tasksDone}/{summary.tasksTotal}</span>
}

/** A plan's or branch's start and duration: the row's second line, ending under its task count. */
function SpanLine({ summary, nowMs }: { summary: PlanTreeSummary; nowMs: number }) {
  const { span } = summary
  if (span === null) return null
  const text = `${formatClock(span.startedMs)} · ${formatDuration((span.endedMs ?? nowMs) - span.startedMs)}`
  return <span data-cell="span" style={{ gridColumn: SECOND_LINE_COLUMNS, gridRow: 2 }} className={cn(FIGURE_TEXT, "truncate pl-1 pr-1 text-right text-ink-faint")}>{text}</span>
}

/** A branch's open points, at its title cell's end. */
function OpenPoints({ summary }: { summary: PlanTreeSummary }) {
  if (summary.openPoints === 0) return null
  return <span className={cn(FIGURE_TEXT, "ml-auto shrink-0 text-ink-faint")}>{summary.openPoints} open</span>
}

/** A commit's muted short hash and its title. */
function CommitLine({ commit }: { commit: GraphCommit }) {
  return (
    <span className="flex min-w-0 items-baseline gap-1.5 pl-1">
      <span className={cn(MONO, "shrink-0 text-[9px] text-ink-faint")}>{commit.hash}</span>
      <span className="truncate font-sans text-[10px] text-ink-muted">{commit.title}</span>
    </span>
  )
}

function TaskRows({ task, placement, axis, nowMs }: { task: PlanTreeTask; placement: Placement; axis: TimeAxis | null; nowMs: number }) {
  return (
    <>
      <RowFrame>
        <Lead placement={placement} status={task.status} hasChildrenShown={task.agents.length > 0} />
        <span style={{ gridColumn: WIDE_COLUMNS }} className="flex min-w-0 items-baseline gap-1.5 pl-1">
          {task.commit && <span className={cn(MONO, "shrink-0 text-[9px] text-ink-faint")}>{task.commit.hash}</span>}
          <span className={cn("truncate font-sans text-[10px]", task.status === "running" ? "text-ink" : "text-ink-muted")}>{task.title}</span>
        </span>
      </RowFrame>
      {task.agents.map((agent, index) => (
        <AgentRow key={agent.handle} agent={agent} placement={childPlacement(placement, index === task.agents.length - 1)} axis={axis} nowMs={nowMs} />
      ))}
    </>
  )
}

/** A closing line of the tree: a branch's merge into the plan, or the plan's landing commit. */
function ClosingRow({ placement, children }: { placement: Placement; children: ReactNode }) {
  return (
    <RowFrame>
      <Lead placement={placement} status={null} />
      <span style={{ gridColumn: WIDE_COLUMNS }} className="flex min-w-0 items-baseline">{children}</span>
    </RowFrame>
  )
}

const BRANCH_TITLE = "min-w-0 truncate font-sans text-[12px] font-medium text-ink"

function BranchRows({ branch, planTitle, placement, isOpen, onToggle, onOpenSpecification, axis, nowMs }: {
  branch: PlanTreeBranch
  planTitle: string
  placement: Placement
  isOpen: boolean
  onToggle: () => void
  onOpenSpecification?: (specification: BrainstormSpecification) => void
  axis: TimeAxis | null
  nowMs: number
}) {
  const { specification } = branch
  const isTitleOpenable = specification !== null && onOpenSpecification !== undefined
  const isMerged = branch.status === "done"
  const childCount = branch.agents.length + branch.tasks.length + (isMerged ? 1 : 0)
  const isLastChild = (index: number) => index === childCount - 1
  const chevron = <ChevronRight aria-hidden className={cn("h-3 w-3 text-ink-faint transition-transform", isOpen && "rotate-90")} />
  const lead = <Lead placement={placement} status={branch.status} hasChildrenShown={isOpen && childCount > 0} chevron={chevron} />
  return (
    <>
      <RowFrame onClick={isTitleOpenable ? undefined : onToggle} expanded={isTitleOpenable ? undefined : isOpen} title={tokensTooltip(branch.summary.tokens)}
        secondLine={<SpanLine summary={branch.summary} nowMs={nowMs} />}>
        {isTitleOpenable ? (
          // The title is its own button, so the row cannot be one: only the lead cell toggles.
          <button type="button" aria-expanded={isOpen} aria-label={`${isOpen ? "Collapse" : "Expand"} ${branch.title}`} onClick={onToggle} className="h-full text-left">
            {lead}
          </button>
        ) : lead}
        <span style={{ gridColumn: TITLE_COLUMNS }} className="flex min-w-0 items-baseline gap-2 pl-1 pr-3">
          {isTitleOpenable
            ? <button type="button" role="link" className={cn(BRANCH_TITLE, "text-left hover:underline")} onClick={() => onOpenSpecification(specification)}>{branch.title}</button>
            : <span className={BRANCH_TITLE}>{branch.title}</span>}
          <OpenPoints summary={branch.summary} />
        </span>
        <TaskCount summary={branch.summary} />
        <FigureValues tokens={branch.summary.tokens} cost={branch.summary.cost} />
      </RowFrame>
      {isOpen && (
        <>
          {branch.agents.map((agent, index) => (
            <AgentRow key={agent.handle} agent={agent} placement={childPlacement(placement, isLastChild(index))} axis={axis} nowMs={nowMs} />
          ))}
          {branch.tasks.map((task, index) => (
            <TaskRows key={task.id} task={task} placement={childPlacement(placement, isLastChild(branch.agents.length + index))} axis={axis} nowMs={nowMs} />
          ))}
          {isMerged && (
            <ClosingRow placement={childPlacement(placement, true)}>
              <span className="truncate pl-1 font-sans text-[10px] text-ink-faint">merged into {planTitle}</span>
            </ClosingRow>
          )}
        </>
      )}
    </>
  )
}

/** Where the pointer is over the timeline: its fraction of the axis and its row's top. */
interface Crosshair { fraction: number; rowTopPx: number }

/** The now line while the plan runs, and the hover crosshair with its time, over the timeline column of every row. */
function TimelineOverlay({ axis, isPlanRunning, nowMs, crosshair }: { axis: TimeAxis | null; isPlanRunning: boolean; nowMs: number; crosshair: Crosshair | null }) {
  if (axis === null) return null
  const crosshairMs = crosshair && axis.startMs + crosshair.fraction * (axis.endMs - axis.startMs)
  return (
    <div aria-hidden className="pointer-events-none absolute inset-y-0" style={{ left: TIMELINE_LEFT_PX, right: TIMELINE_RIGHT_PX }}>
      {isPlanRunning && <span data-now-line="" className="absolute inset-y-0 w-px bg-ink-muted/60" style={{ left: `${axisPercent(axis, nowMs)}%` }} />}
      {crosshair && crosshairMs !== null && (
        <>
          <span className="absolute inset-y-0 w-px bg-ink-faint/60" style={{ left: `${crosshair.fraction * 100}%` }} />
          <span
            className={cn(MONO, "absolute ml-1 rounded bg-surface px-0.5 text-[9px] leading-none text-ink-muted")}
            style={{ left: `${crosshair.fraction * 100}%`, top: crosshair.rowTopPx + 1 }}
          >
            {formatClock(crosshairMs)}
          </span>
        </>
      )}
    </div>
  )
}

/** One plan's tree: the plan row (the card's only title), what waits below it, its agents and branches, then its landing commit. */
export function PlanTree({ tree, planTitle, planHeader, belowPlanRow, onOpenSpecification }: {
  tree: PlanTreeModel
  planTitle: string
  /** Replaces the plan row's plain title and task count: the caller's title row with its controls (rename, delete, approval), its TaskCount right after the title. */
  planHeader?: ReactNode
  /** Shown under the plan row, outside it: the card's refusal and the open questions waiting on the owner. */
  belowPlanRow?: ReactNode
  /** Makes a specification branch's title open that specification; minors branches stay inert. */
  onOpenSpecification?: (specification: BrainstormSpecification) => void
}) {
  const isPlanRunning = tree.status === "running"
  const hasRunningAgent = tree.summary.span?.endedMs === null
  const nowMs = useNowMs(NOW_TICK_MS, isPlanRunning || hasRunningAgent)
  const axis = axisOf(tree.summary.span, isPlanRunning, nowMs)
  const [openOverrides, setOpenOverrides] = useState<ReadonlyMap<string, boolean>>(new Map())
  const [crosshair, setCrosshair] = useState<Crosshair | null>(null)

  const isBranchOpen = (branch: PlanTreeBranch) => openOverrides.get(branch.id) ?? branch.status !== "done"
  const toggleBranch = (branch: PlanTreeBranch) => setOpenOverrides((overrides) => new Map(overrides).set(branch.id, !isBranchOpen(branch)))

  const trackPointer = (event: PointerEvent<HTMLDivElement>) => {
    const bounds = event.currentTarget.getBoundingClientRect()
    const timelineWidthPx = bounds.width - TIMELINE_LEFT_PX - TIMELINE_RIGHT_PX
    const fraction = (event.clientX - bounds.left - TIMELINE_LEFT_PX) / timelineWidthPx
    const isOverTimeline = timelineWidthPx > 0 && fraction >= 0 && fraction <= 1
    const rowTopPx = Math.floor((event.clientY - bounds.top) / ROW_HEIGHT_PX) * ROW_HEIGHT_PX
    setCrosshair(isOverTimeline ? { fraction, rowTopPx } : null)
  }

  const childCount = tree.agents.length + tree.branches.length + (tree.landing ? 1 : 0)
  const rootChild = (index: number) => childPlacement(ROOT, index === childCount - 1)
  return (
    <div className="overflow-x-auto">
    <div aria-label={planTitle} className="relative" style={{ minWidth: MIN_TREE_WIDTH_PX }} onPointerMove={trackPointer} onPointerLeave={() => setCrosshair(null)}>
      <FigureHeader />
      <RowFrame title={tokensTooltip(tree.summary.tokens)} isTall={planHeader !== undefined} secondLine={<SpanLine summary={tree.summary} nowMs={nowMs} />}>
        <Lead placement={ROOT} status={tree.status} hasChildrenShown={childCount > 0} />
        <span style={{ gridColumn: TITLE_COLUMNS }} className="flex min-w-0 items-baseline gap-2 pl-1 pr-3">
          {planHeader === undefined
            ? <span title={planTitle} className="min-w-0 truncate font-sans text-[15px] font-semibold text-ink">{planTitle}</span>
            : <div className="min-w-0 flex-1">{planHeader}</div>}
          {/* The caller's title row already names the open points. */}
          {planHeader === undefined && <OpenPoints summary={tree.summary} />}
        </span>
        <TaskCount summary={tree.summary} />
        <FigureValues tokens={tree.summary.tokens} cost={tree.summary.cost} />
      </RowFrame>
      {belowPlanRow !== undefined && <div className="flex min-w-0 flex-col gap-0.5 py-0.5" style={{ paddingLeft: INDENT_PX }}>{belowPlanRow}</div>}
      {tree.agents.map((agent, index) => (
        <AgentRow key={agent.handle} agent={agent} placement={rootChild(index)} axis={axis} nowMs={nowMs} />
      ))}
      {tree.branches.map((branch, index) => (
        <BranchRows
          key={branch.id}
          branch={branch}
          planTitle={planTitle}
          placement={rootChild(tree.agents.length + index)}
          isOpen={isBranchOpen(branch)}
          onToggle={() => toggleBranch(branch)}
          onOpenSpecification={onOpenSpecification}
          axis={axis}
          nowMs={nowMs}
        />
      ))}
      {tree.landing && (
        <ClosingRow placement={rootChild(childCount - 1)}>
          <CommitLine commit={tree.landing} />
        </ClosingRow>
      )}
      <TimelineOverlay axis={axis} isPlanRunning={isPlanRunning} nowMs={nowMs} crosshair={crosshair} />
    </div>
    </div>
  )
}
