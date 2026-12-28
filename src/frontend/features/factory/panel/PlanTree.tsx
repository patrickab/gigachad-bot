// A plan card's tree (contract plan-tree-model): the plan row, its specification and minors branches, their tasks and
// agents, each agent with a timeline bar on the plan's time axis.
// - In the sidebar (`SlimTreeContext`) no figures and no bars, elsewhere one view for every card, switched by a button among the card's actions (`useTreeViewAction`) and kept in localStorage (`useTreeView`): figures shows the
//   figure columns and no bars; timeline hides the figure columns, so bars, now line and crosshair take their width
// - Computes only offsets on the plan's axis (`tree.summary.span`, to now while the plan runs) and durations to now
// - Every row shares one three-column grid: text (an agent's tier and role), timeline, figures. Each cell names its
//   column, so no cell lands in another's by auto-placement. The timeline column's pixel position is known from the
//   fixed columns, which places the now line and the hover crosshair in one overlay over all rows
// - Indentation: a row's status mark sits at its depth, its text starts after the mark (a branch's after its chevron),
//   so a branch's children start one level deeper than the branch. Tree guides are drawn over the row's full height,
//   so they run on through a row's two lines and into the next row without a gap
// - The card's top line: the plan's title (the caller's title row) at the top-left, the three figure columns' names
//   (cached, uncached, output) at the right; the cost sits in the title's facts. Below it the tree's root row: the plan's status mark, task count,
//   start and duration side by side in small text, figures. A branch takes two lines: first its status mark, chevron,
//   task count, title (where the elbow enters) and figures, then its timeline bar on the plan's axis, as an agent's
// - Agent, branch and plan rows show only values in fixed-width, right-aligned cells, units (M, k) in the value,
//   uncached input as a plain count; an absent figure shows "–"
// - A branch title drops what every row repeats: a minors branch reads "minor findings", a specification's
//   `type(scope):` prefix becomes a small tag (the scope, else the type)
// - A finished plan shows only its header and plan row; the plan row toggles the rest. An active plan starts open
// - A plan that is not loaded opens like any other: `unloadedPart` then stands where its agents and branches will be
// - The tree scrolls horizontally below its minimum width; the title area shrinks first (ellipsis)
// - Agent rows carry no name: the task row above names the work
// - No native tooltips: the rows show their figures already. Only a truncated specification title shows its full text in
//   a hover card (SpecTitle), portalled so the tree's horizontal scroll does not clip it
// - Text tones follow the chat's body text (--ink-muted); --ink stays for running work only
// - An agent row opens its agent's page by handle (./agentWindow, contract agent-window); without a window
//   host the rows are inert
// - Status marks and colours are its own; formatting is shared (./figures); guides, mark slots, row frame and figure
//   columns are the shared tree look (components/ui/TreeGuides), also drawn by the agent docs page's map tree
"use client"

import { createContext, useContext, useEffect, useRef, useState, type ComponentProps, type CSSProperties, type PointerEvent, type ReactNode } from "react"
import { useUserSetting } from "@/lib/settings/userSettings"
import { createPortal } from "react-dom"
import { surfaceClass } from "@/components/ui/PillPopover"
import { ChartGantt, Hash } from "lucide-react"
import {
  ROOT_PLACEMENT, TREE_LABEL_TEXT, TREE_LINE_HEIGHT_PX as LINE_HEIGHT_PX, TREE_META_TEXT, TREE_ROW, TreeChevron, TreeLead, TreeMark,
  TreeMetaHeaders, TreeMetaValues, childPlacement, textStartPx, type Placement, type TreeMetaColumn,
} from "@/components/ui/TreeGuides"
import type { GraphCommit } from "agent-factory/answers"
import type { BrainstormSpecification } from "@/lib/domain/brainstorm"
import { useNowMs } from "@/hooks/useNowMs"
import type { RowAction } from "@/components/ui/ListRow"
import { StatusDot, type StatusTone } from "@/components/ui/StatusDot"
import { cn } from "@/lib/utils"
import { useAgentWindow } from "./agentWindow"
import type { PlanTree as PlanTreeModel, PlanTreeAgent, PlanTreeBranch, PlanTreeSummary, PlanTreeTask, TreeSpan, TreeStatus, TreeTokens } from "./planTree"
import { formatCost, formatDuration, formatTokens } from "@/lib/domain/factory"

const NOW_TICK_MS = 1_000
/** A plan's root row and a branch's title line. */
const TALL_LINE_PX = 26
/** A branch's timeline line under its title: smaller than a row line. */
const META_LINE_PX = 14
const LINE_STYLE: CSSProperties = { height: LINE_HEIGHT_PX }
/** Task agents sit deepest: plan 0, branch 1, task 2, agent 3. */
const MAX_DEPTH = 3
const TIER_PX = 36
const ROLE_PX = 76
/** The text column: the deepest agent's mark, its tier and role. */
const LABEL_PX = textStartPx(MAX_DEPTH + 1) + TIER_PX + ROLE_PX
/** The unnamed task count column, as wide as "25/25" at 11 px. */
const COUNT_PX = 36
const TIMELINE_MIN_PX = 48
/** The figure columns, in order; each as wide as its longest value or header plus a gap. */
const FIGURE_COLUMNS: readonly TreeMetaColumn<"cached" | "uncached" | "output">[] = [
  { key: "cached", header: "cached", chars: 9 },
  { key: "uncached", header: "uncached", chars: 10 },
  { key: "output", header: "output", chars: 9 },
]
/** Advance of one character of the 9 px monospace figure text (0.6 em). */
const FIGURE_CHAR_PX = 5.4
const FIGURES_PX = Math.ceil(FIGURE_COLUMNS.reduce((sum, { chars }) => sum + chars, 0) * FIGURE_CHAR_PX) + 4
const ABSENT_FIGURE = "–"
/** Room between the timeline cell's edges and its axis. */
const TIMELINE_INSET_PX = 6
const TIMELINE_LEFT_PX = LABEL_PX + TIMELINE_INSET_PX
/** Figures: the tree with its figure columns and no bars. Timeline: the bars take the figure columns' width. */
export type TreeView = "figures" | "timeline"
/** The one view every plan card shows: the per-user `plan_tree_view` setting. */
export function useTreeView(): [TreeView, (view: TreeView) => void] {
  return useUserSetting("plan_tree_view")
}
/** Whether the trees below stand in a slim sidebar: they show neither figures nor bars and never scroll sideways. */
export const SlimTreeContext = createContext(false)
type ShownView = TreeView | "slim"
const ViewContext = createContext<ShownView>("figures")
const figuresPx = (view: ShownView) => (view === "figures" ? FIGURES_PX : 0)
const gridColumns = (view: ShownView) => view === "slim" ? "minmax(0, 1fr) 0px 0px" : `${LABEL_PX}px minmax(${TIMELINE_MIN_PX}px, 1fr) ${figuresPx(view)}px`
const timelineRightPx = (view: ShownView) => figuresPx(view) + TIMELINE_INSET_PX
const MIN_TREE_WIDTH_PX = LABEL_PX + TIMELINE_MIN_PX + FIGURES_PX
const LABEL_COLUMN = 1
const TIMELINE_COLUMN = 2
const FIGURES_COLUMN = 3
/** A plan's or branch's text: up to the figures. */
const TEXT_COLUMNS = "1 / 3"
/** A row without figures: its text runs through the figure columns. */
const WIDE_COLUMNS = "1 / 4"

const MONO = "font-mono tabular-nums"
/** Keeps the title and the controls below it as wide as the card shows, while a narrow card scrolls its tree sideways. */
const IN_SIGHT_CLASS = "sticky left-0 min-w-0 max-w-[100cqw]"

/** Epoch ms where the plan's axis starts and ends. */
interface TimeAxis { startMs: number; endMs: number }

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

/** Statuses of work under way, drawn as a turning ring, or as the shared progress dot where the row counts its tasks. */
type LiveStatus = "running" | "landing"
const LIVE_MARKS: Record<LiveStatus, { className: string; tone: StatusTone; label: string }> = {
  running: { className: "border-t-working", tone: "active", label: "Running" },
  landing: { className: "border-t-warning", tone: "landing", label: "In review or merging" },
}
const isLive = (status: TreeStatus): status is LiveStatus => status in LIVE_MARKS

const STATUS_MARKS: Record<Exclude<TreeStatus, LiveStatus>, { glyph: string; className: string; label: string }> = {
  done: { glyph: "✓", className: "text-diff-added", label: "Done" },
  cancelled: { glyph: "✗", className: "text-ink-faint", label: "Cancelled" },
  blocked: { glyph: "!", className: "text-warning", label: "Blocked" },
  waiting: { glyph: "○", className: "text-ink-faint", label: "Waiting" },
}

/** The share of a plan's or branch's tasks that are done, 0 to 1. */
const doneShareOf = ({ tasksDone, tasksTotal }: PlanTreeSummary) => (tasksTotal === 0 ? 0 : tasksDone / tasksTotal)

/** A row's status mark, centred on its line: live, a turning ring or the progress dot of its `doneShare`, else its glyph. */
function StatusMark({ status, doneShare, depth, lineHeight }: { status: TreeStatus; doneShare?: number; depth: number; lineHeight: number }) {
  if (isLive(status)) {
    const { className, tone, label } = LIVE_MARKS[status]
    return (
      <TreeMark depth={depth} lineHeight={lineHeight} label={label}>
        {doneShare === undefined
          ? <span className={cn("h-2 w-2 animate-spin rounded-full border border-ink-faint motion-reduce:animate-none", className)} />
          : <StatusDot tone={tone} share={doneShare} />}
      </TreeMark>
    )
  }
  const { glyph, className, label } = STATUS_MARKS[status]
  return <TreeMark depth={depth} lineHeight={lineHeight} label={label} className={className}>{glyph}</TreeMark>
}

/** A row's tree marks (TreeLead) with its status mark. */
function Lead({ placement, status, doneShare, lineHeight = LINE_HEIGHT_PX, ...props }: Omit<ComponentProps<typeof TreeLead>, "mark"> & { status: TreeStatus | null; doneShare?: number }) {
  const mark = status !== null && <StatusMark status={status} doneShare={doneShare} depth={placement.depth} lineHeight={lineHeight} />
  return <TreeLead placement={placement} mark={mark} lineHeight={lineHeight} {...props} />
}

const figureText = (value: number | null | undefined, format: (known: number) => string) =>
  value === null || value === undefined ? ABSENT_FIGURE : format(value)

/** Cache read plus cache write; null when either is unknown. */
function cachedTokens(tokens: TreeTokens | null): number | null {
  if (tokens === null || tokens.cacheRead === null || tokens.cacheWrite === null) return null
  return tokens.cacheRead + tokens.cacheWrite
}

/** Uncached input stays small: a plain count, no unit. */
const formatCount = (count: number) => Math.round(count).toLocaleString("en-US")

/** A row's token values, centred on its line, in the columns the header names; cost sits next to the plan's title. */
function FigureValues({ tokens, lineHeight = LINE_HEIGHT_PX, gridRow }: { tokens: TreeTokens | null; lineHeight?: number; gridRow?: number }) {
  const view = useContext(ViewContext)
  if (view !== "figures") return null
  const texts = {
    cached: figureText(cachedTokens(tokens), formatTokens),
    uncached: figureText(tokens?.input, formatCount),
    output: figureText(tokens?.output, formatTokens),
  }
  return <TreeMetaValues columns={FIGURE_COLUMNS} texts={texts} cell="figures" style={{ height: lineHeight, gridColumn: FIGURES_COLUMN, gridRow }} />
}

/** The card's top line: the plan's title at the top-left, the figure columns' names at the right, aligned with their values. */
function CardHeader({ title }: { title: ReactNode }) {
  const view = useContext(ViewContext)
  return (
    <div style={{ gridTemplateColumns: gridColumns(view), minHeight: TALL_LINE_PX }} className="grid w-full items-center">
      <div data-cell="title" style={{ gridColumn: TEXT_COLUMNS }} className={cn("pr-3", IN_SIGHT_CLASS)}>{title}</div>
      {view === "figures" && <TreeMetaHeaders columns={FIGURE_COLUMNS} cell="figure-header" style={{ gridColumn: FIGURES_COLUMN }} />}
    </div>
  )
}

/** Switches the view of every plan card, as an action of a card's head. */
export function useTreeViewAction(): RowAction | null {
  const [view, setView] = useTreeView()
  if (useContext(SlimTreeContext)) return null
  return view === "figures"
    ? { icon: ChartGantt, label: "Show timeline", onClick: () => setView("timeline") }
    : { icon: Hash, label: "Show figures", onClick: () => setView("figures") }
}

/** Two icon buttons choosing the view of every plan card; the caller places it in the card's title row, after the status dot. */
export function TreeViewSwitch() {
  const [view, setView] = useTreeView()
  const option = (value: TreeView, label: string, icon: ReactNode) => (
    <button type="button" aria-label={label} aria-pressed={view === value} onClick={() => setView(value)}
      className={cn("flex h-5 w-5 items-center justify-center rounded hover:bg-hover", view === value ? "text-ink-muted" : "text-ink-faint/60")}>
      {icon}
    </button>
  )
  return (
    <span className="flex shrink-0 items-center">
      {option("figures", "Show figures", <Hash aria-hidden className="h-3 w-3" />)}
      {option("timeline", "Show timeline", <ChartGantt aria-hidden className="h-3 w-3" />)}
    </span>
  )
}

const ROW = cn(TREE_ROW, "grid items-start")

/** One row of the shared grid, as tall as its lines; a button when it has an action. */
function RowFrame({ onClick, expanded, label, agentHandle, partId, children }: {
  onClick?: () => void
  expanded?: boolean
  /** The button's accessible name, when its text is only figures. */
  label?: string
  /** Marks an agent's row with its handle. */
  agentHandle?: string
  /** Marks the row of a branch or task with its id. */
  partId?: string
  children: ReactNode
}) {
  const style: CSSProperties = { gridTemplateColumns: gridColumns(useContext(ViewContext)) }
  if (onClick === undefined) return <div data-row="" data-part={partId} data-agent={agentHandle} style={style} className={ROW}>{children}</div>
  return (
    <button type="button" data-row="" data-part={partId} data-agent={agentHandle} aria-expanded={expanded} aria-label={label} onClick={onClick} style={style} className={ROW}>
      {children}
    </button>
  )
}

/** An agent's or branch's bar on a faint track: placed by its span on the axis; a running bar reaches now with a live end. */
function TimelineBar({ span, axis, nowMs, height = LINE_HEIGHT_PX, gridRow }: {
  span: TreeSpan | null
  axis: TimeAxis | null
  nowMs: number
  height?: number
  gridRow?: number
}) {
  const view = useContext(ViewContext)
  if (view !== "timeline") return null
  const isRunning = span !== null && span.endedMs === null
  const startPercent = span && axis ? axisPercent(axis, span.startedMs) : null
  const endPercent = span && axis ? axisPercent(axis, span.endedMs ?? nowMs) : null
  return (
    <span className="relative" style={{ height, gridColumn: TIMELINE_COLUMN, gridRow, marginInline: TIMELINE_INSET_PX }}>
      <span className="absolute inset-x-0 top-1/2 h-px -translate-y-1/2 bg-ink-faint/40" />
      {startPercent !== null && endPercent !== null && (
        <span
          data-bar=""
          className={cn("absolute top-1/2 h-0.5 -translate-y-1/2 rounded-full", isRunning ? "bg-ink-muted" : "bg-ink-faint")}
          style={{ left: `${startPercent}%`, width: `${endPercent - startPercent}%`, minWidth: 1 }}
        >
          {isRunning && <span role="img" aria-label="Live" className="absolute -right-0.5 top-1/2 h-1.5 w-1.5 -translate-y-1/2 animate-pulse rounded-full bg-working motion-reduce:animate-none" />}
        </span>
      )}
    </span>
  )
}

function AgentRow({ agent, placement, axis, nowMs }: { agent: PlanTreeAgent; placement: Placement; axis: TimeAxis | null; nowMs: number }) {
  const openAgentWindow = useAgentWindow()
  const onClick = openAgentWindow === null ? undefined : () => openAgentWindow(agent.handle)
  return (
    <RowFrame onClick={onClick} agentHandle={agent.handle}>
      <Lead placement={placement} status={agent.status} />
      <span data-cell="text" style={{ ...LINE_STYLE, gridColumn: LABEL_COLUMN, paddingLeft: textStartPx(placement.depth + 1) }}
        className={cn(MONO, "flex min-w-0 items-center text-[10px] text-ink-faint")}>
        <span className="shrink-0 truncate" style={{ width: TIER_PX }}>{agent.tier ?? ""}</span>
        <span className="min-w-0 truncate" style={{ width: ROLE_PX }}>{agent.role}</span>
      </span>
      <TimelineBar span={agent.span} axis={axis} nowMs={nowMs} />
      <FigureValues tokens={agent.tokens} />
    </RowFrame>
  )
}

/** A plan's or branch's tasks done/total: an unnamed fixed-width column, so what follows lines up. */
function TaskCount({ summary }: { summary: PlanTreeSummary }) {
  return (
    <span data-cell="task-count" style={{ width: COUNT_PX }} className={cn(MONO, "shrink-0 text-[11px] text-ink-muted")}>
      {summary.tasksDone}/{summary.tasksTotal}
    </span>
  )
}

/** A plan's start and duration side by side, in small text; nothing without a span. */
function SpanText({ summary, nowMs }: { summary: PlanTreeSummary; nowMs: number }) {
  const { span } = summary
  if (span === null) return null
  return (
    <span data-cell="span" className={cn(MONO, "shrink-0 whitespace-pre text-[9px] text-ink-faint")}>
      {formatClock(span.startedMs)} · {formatDuration((span.endedMs ?? nowMs) - span.startedMs)}
    </span>
  )
}

/** A branch's open points, at its title line's end. */
function OpenPoints({ summary }: { summary: PlanTreeSummary }) {
  if (summary.openPoints === 0) return null
  return <span className={cn(TREE_META_TEXT, "ml-auto shrink-0 text-ink-faint")}>{summary.openPoints} open</span>
}

/** A commit's muted short hash and its title. */
function CommitLine({ commit }: { commit: GraphCommit }) {
  return (
    <span className="flex min-w-0 items-center gap-1.5">
      <span className={cn(MONO, "shrink-0 text-[9px] text-ink-faint")}>{commit.hash}</span>
      <span className={cn(TREE_LABEL_TEXT, "text-ink-muted")}>{commit.title}</span>
    </span>
  )
}

/** A one-line row's text after its mark, through the figure columns. */
function WideText({ placement, children }: { placement: Placement; children: ReactNode }) {
  return (
    <span data-cell="text" style={{ ...LINE_STYLE, gridColumn: WIDE_COLUMNS, paddingLeft: textStartPx(placement.depth + 1) }}
      className="flex min-w-0 items-center gap-1.5 pr-1">
      {children}
    </span>
  )
}

function TaskRows({ task, isFocused, placement, axis, nowMs }: { task: PlanTreeTask; isFocused: boolean; placement: Placement; axis: TimeAxis | null; nowMs: number }) {
  return (
    <>
      <RowFrame partId={task.id}>
        <Lead placement={placement} status={task.status} hasChildrenShown={task.agents.length > 0} />
        <WideText placement={placement}>
          {task.commit && <span className={cn(MONO, "shrink-0 text-[9px] text-ink-faint")}>{task.commit.hash}</span>}
          <span className={cn(TREE_LABEL_TEXT, isFocused || isLive(task.status) ? "text-ink" : "text-ink-muted")}>{task.title}</span>
        </WideText>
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
      <WideText placement={placement}>{children}</WideText>
    </RowFrame>
  )
}

const BRANCH_TITLE = "min-w-0 truncate font-sans text-[13px] font-medium text-ink-muted"
/** A conventional commit title: type, optional scope, the rest. */
const CONVENTIONAL_TITLE = /^(\w+)(?:\(([^)]+)\))?!?:\s+(.*)$/

/** A branch's title without what every row repeats: a minors branch reads "minor findings" (muted), a specification
 * drops its `type(scope):` prefix and keeps the scope (else the type) as a small tag. */
function branchTitleParts(branch: PlanTreeBranch): { tag: string | null; text: string; isMinors: boolean } {
  if (branch.kind === "minors") return { tag: null, text: "minor findings", isMinors: true }
  return { ...conventionalParts(branch.title), isMinors: false }
}

/** A conventional commit title's scope (else type) as tag and the rest; no tag for another title. */
function conventionalParts(title: string): { tag: string | null; text: string } {
  const match = CONVENTIONAL_TITLE.exec(title)
  return match === null ? { tag: null, text: title } : { tag: match[2] ?? match[1], text: match[3] }
}

function TitleTag({ tag }: { tag: string }) {
  return <span className={cn(MONO, "shrink-0 rounded bg-hover px-1 text-[9px] leading-[14px] text-ink-faint")}>{tag}</span>
}

/** A title in a card's header like a specification's row: its conventional prefix as a tag, the rest truncated, whole on hover. */
export function ConventionalTitle({ title, className }: { title: string; className?: string }) {
  const { tag, text } = conventionalParts(title)
  return (
    <span className="flex min-w-0 items-center gap-1.5">
      {tag !== null && <TitleTag tag={tag} />}
      <SpecTitle title={text} className={className} />
    </span>
  )
}
const HOVER_DELAY_MS = 300

/** A specification's title; when truncated, hovering shows the whole title in a card below it after a short delay. */
function SpecTitle({ title, onOpen, className }: { title: string; onOpen?: () => void; className?: string }) {
  const ref = useRef<HTMLElement | null>(null)
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const [anchor, setAnchor] = useState<{ left: number; top: number; width: number } | null>(null)
  const show = () => {
    const element = ref.current
    if (element === null || element.scrollWidth <= element.clientWidth) return
    timer.current = setTimeout(() => {
      const rect = element.getBoundingClientRect()
      setAnchor({ left: rect.left, top: rect.bottom + 4, width: Math.max(rect.width, 280) })
    }, HOVER_DELAY_MS)
  }
  const hide = () => {
    if (timer.current !== null) clearTimeout(timer.current)
    timer.current = null
    setAnchor(null)
  }
  const handlers = { onMouseEnter: show, onMouseLeave: hide }
  const card = anchor !== null && createPortal(
    <div role="tooltip" style={{ position: "fixed", left: anchor.left, top: anchor.top, maxWidth: Math.min(anchor.width, 480) }}
      className={cn(surfaceClass, "pointer-events-none z-50 px-3 py-2 font-sans text-xs leading-relaxed text-ink-muted")}>
      {title}
    </div>,
    document.body,
  )
  return (
    <>
      {onOpen !== undefined
        ? <button ref={(node) => { ref.current = node }} type="button" role="link" {...handlers} onClick={onOpen}
            className={cn(BRANCH_TITLE, "text-left hover:text-ink hover:underline", className)}>{title}</button>
        : <span ref={(node) => { ref.current = node }} {...handlers} className={cn(BRANCH_TITLE, className)}>{title}</span>}
      {card}
    </>
  )
}

function BranchRows({ branch, planTitle, placement, isOpen, onToggle, onOpenSpecification, focusId, axis, nowMs }: {
  branch: PlanTreeBranch
  planTitle: string
  placement: Placement
  isOpen: boolean
  onToggle: () => void
  onOpenSpecification?: (specification: BrainstormSpecification) => void
  focusId?: string
  axis: TimeAxis | null
  nowMs: number
}) {
  const { specification } = branch
  const isTitleOpenable = specification !== null && onOpenSpecification !== undefined
  const isMerged = branch.status === "done"
  const childCount = branch.agents.length + branch.tasks.length + (isMerged ? 1 : 0)
  const isLastChild = (index: number) => index === childCount - 1
  const titleParts = branchTitleParts(branch)
  const titleClass = cn(titleParts.isMinors && "font-normal text-ink-faint", branch.id === focusId && "text-ink")
  const chevronIcon = <TreeChevron isOpen={isOpen} />
  // The title is its own button, so the row cannot be one: only the chevron toggles.
  const chevron = isTitleOpenable
    ? (
      <button type="button" aria-expanded={isOpen} aria-label={`${isOpen ? "Collapse" : "Expand"} ${branch.title}`} onClick={onToggle}
        className="flex h-full w-full items-center justify-end">
        {chevronIcon}
      </button>
    )
    : chevronIcon
  return (
    <>
      <RowFrame partId={branch.id} onClick={isTitleOpenable ? undefined : onToggle} expanded={isTitleOpenable ? undefined : isOpen}>
        <Lead placement={placement} status={branch.status} doneShare={doneShareOf(branch.summary)} hasChildrenShown={isOpen && childCount > 0} chevron={chevron}
          lineHeight={TALL_LINE_PX} />
        <span data-cell="text" style={{ height: TALL_LINE_PX, gridColumn: TEXT_COLUMNS, gridRow: 1, paddingLeft: textStartPx(placement.depth + 2) }}
          className="flex min-w-0 items-center gap-1.5 pr-1">
          <TaskCount summary={branch.summary} />
          {titleParts.tag !== null && <TitleTag tag={titleParts.tag} />}
          {isTitleOpenable
            ? <SpecTitle title={titleParts.text} className={titleClass} onOpen={() => onOpenSpecification(specification)} />
            : <SpecTitle title={titleParts.text} className={titleClass} />}
          <OpenPoints summary={branch.summary} />
        </span>
        <FigureValues tokens={branch.summary.tokens} lineHeight={TALL_LINE_PX} gridRow={1} />
        <TimelineBar span={branch.summary.span} axis={axis} nowMs={nowMs} height={META_LINE_PX} gridRow={2} />
      </RowFrame>
      {isOpen && (
        <>
          {branch.agents.map((agent, index) => (
            <AgentRow key={agent.handle} agent={agent} placement={childPlacement(placement, isLastChild(index))} axis={axis} nowMs={nowMs} />
          ))}
          {branch.tasks.map((task, index) => (
            <TaskRows key={task.id} task={task} isFocused={task.id === focusId} placement={childPlacement(placement, isLastChild(branch.agents.length + index))} axis={axis} nowMs={nowMs} />
          ))}
          {isMerged && (
            <ClosingRow placement={childPlacement(placement, true)}>
              <span className={cn(TREE_LABEL_TEXT, "text-ink-faint")}>merged into {planTitle}</span>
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
  const view = useContext(ViewContext)
  if (axis === null || view !== "timeline") return null
  const crosshairMs = crosshair && axis.startMs + crosshair.fraction * (axis.endMs - axis.startMs)
  return (
    <div aria-hidden className="pointer-events-none absolute inset-y-0" style={{ left: TIMELINE_LEFT_PX, right: timelineRightPx(view) }}>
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
export function PlanTree({ tree, unloadedPart, planTitle, planHeader, focusId, belowPlanRow, onOpenSpecification }: {
  tree: PlanTreeModel
  /** What the open plan shows in place of the agents and branches `tree` does not hold yet; mounted only while the plan is open. */
  unloadedPart?: ReactNode
  planTitle: string
  /** Replaces the plan row's status mark and plain title: the caller's title row with its controls (rename,
   * delete), starting with its status dot in a 12 px box (`PLAN_TEXT_PX`). */
  planHeader?: ReactNode
  /** The plan, or the specification, wave or task of it, the tree opens for and scrolls to. */
  focusId?: string
  /** Shown under the plan row, outside it: an unstarted plan's approval controls, the card's refusal and the open questions waiting on the owner. */
  belowPlanRow?: ReactNode
  /** Makes a specification branch's title open that specification; minors branches stay inert. */
  onOpenSpecification?: (specification: BrainstormSpecification) => void
}) {
  const isPlanRunning = isLive(tree.status)
  const hasRunningAgent = tree.summary.span?.endedMs === null
  const nowMs = useNowMs(NOW_TICK_MS, isPlanRunning || hasRunningAgent)
  const axis = axisOf(tree.summary.span, isPlanRunning, nowMs)
  const [openOverrides, setOpenOverrides] = useState<ReadonlyMap<string, boolean>>(new Map())
  const [crosshair, setCrosshair] = useState<Crosshair | null>(null)
  const [chosenView] = useTreeView()
  const view = useContext(SlimTreeContext) ? "slim" : chosenView
  // A finished plan shows only its header and plan row until opened; an active plan stays open.
  const [planOpenOverride, setPlanOpenOverride] = useState<boolean | null>(null)
  const isPlanOpen = planOpenOverride ?? (focusId !== undefined || tree.status !== "done")

  const isFocused = (branch: PlanTreeBranch) => branch.id === focusId || branch.tasks.some(({ id }) => id === focusId)
  const isBranchOpen = (branch: PlanTreeBranch) => openOverrides.get(branch.id) ?? (isFocused(branch) || branch.status !== "done")
  const box = useRef<HTMLDivElement>(null)
  const broughtIntoSight = useRef<string | null>(null)
  // Again with every answer until the row is there: an ended plan's branches load after it opened
  useEffect(() => {
    if (focusId === undefined || broughtIntoSight.current === focusId) return
    const row = box.current?.querySelector(`[data-part="${CSS.escape(focusId)}"]`)
    if (!row) return
    broughtIntoSight.current = focusId
    row.scrollIntoView?.({ block: "nearest" })
  }, [focusId, tree])
  const toggleBranch = (branch: PlanTreeBranch) => setOpenOverrides((overrides) => new Map(overrides).set(branch.id, !isBranchOpen(branch)))

  const trackPointer = (event: PointerEvent<HTMLDivElement>) => {
    const bounds = event.currentTarget.getBoundingClientRect()
    const timelineWidthPx = bounds.width - TIMELINE_LEFT_PX - timelineRightPx(view)
    const fraction = (event.clientX - bounds.left - TIMELINE_LEFT_PX) / timelineWidthPx
    const isOverTimeline = timelineWidthPx > 0 && fraction >= 0 && fraction <= 1
    const row = event.target instanceof Element ? event.target.closest("[data-row]") : null
    const rowTopPx = row === null ? 0 : row.getBoundingClientRect().top - bounds.top
    setCrosshair(isOverTimeline ? { fraction, rowTopPx } : null)
  }

  const childCount = tree.agents.length + tree.branches.length + (tree.landing ? 1 : 0)
  const hasChildren = childCount > 0 || unloadedPart !== undefined
  const planChevron = hasChildren
    ? <TreeChevron isOpen={isPlanOpen} />
    : undefined
  const rootChild = (index: number) => childPlacement(ROOT_PLACEMENT, index === childCount - 1)
  const title = planHeader ?? (
    <span className="flex min-w-0 items-center gap-2">
      {view !== "slim" && <TreeViewSwitch />}
      <span className="min-w-0 truncate font-sans text-[15px] font-semibold text-ink-muted">{planTitle}</span>
      <OpenPoints summary={tree.summary} />
      {tree.summary.cost !== null && <span className={cn(MONO, "shrink-0 text-[11px] text-ink-faint")}>{formatCost(tree.summary.cost)}</span>}
    </span>
  )
  return (
    <ViewContext.Provider value={view}>
    <div ref={box} className={cn("@container", view !== "slim" && "overflow-x-auto")}>
    <div aria-label={planTitle} className="relative" style={{ minWidth: view === "slim" ? 0 : MIN_TREE_WIDTH_PX }} onPointerMove={trackPointer} onPointerLeave={() => setCrosshair(null)}>
      <CardHeader title={title} />
      {belowPlanRow !== undefined && <div className={cn("flex flex-col gap-0.5 py-0.5", IN_SIGHT_CLASS)}>{belowPlanRow}</div>}
      <RowFrame onClick={hasChildren ? () => setPlanOpenOverride(!isPlanOpen) : undefined} expanded={hasChildren ? isPlanOpen : undefined}
        label={hasChildren ? `${isPlanOpen ? "Collapse" : "Expand"} ${planTitle}` : undefined}>
        <Lead placement={ROOT_PLACEMENT} status={tree.status} doneShare={doneShareOf(tree.summary)} hasChildrenShown={isPlanOpen && childCount > 0} chevron={planChevron} lineHeight={TALL_LINE_PX} />
        <span data-cell="text" style={{ height: TALL_LINE_PX, gridColumn: TEXT_COLUMNS, paddingLeft: textStartPx(2) }} className="flex min-w-0 items-center gap-1 pr-3">
          <TaskCount summary={tree.summary} />
          <SpanText summary={tree.summary} nowMs={nowMs} />
        </span>
        <FigureValues tokens={tree.summary.tokens} lineHeight={TALL_LINE_PX} />
      </RowFrame>
      {isPlanOpen && unloadedPart !== undefined && <div style={{ paddingLeft: textStartPx(2) }} className="min-w-0 py-0.5">{unloadedPart}</div>}
      {isPlanOpen && tree.agents.map((agent, index) => (
        <AgentRow key={agent.handle} agent={agent} placement={rootChild(index)} axis={axis} nowMs={nowMs} />
      ))}
      {isPlanOpen && tree.branches.map((branch, index) => (
        <BranchRows
          key={branch.id}
          branch={branch}
          planTitle={planTitle}
          placement={rootChild(tree.agents.length + index)}
          isOpen={isBranchOpen(branch)}
          onToggle={() => toggleBranch(branch)}
          onOpenSpecification={onOpenSpecification}
          focusId={focusId}
          axis={axis}
          nowMs={nowMs}
        />
      ))}
      {isPlanOpen && tree.landing && (
        <ClosingRow placement={rootChild(childCount - 1)}>
          <CommitLine commit={tree.landing} />
        </ClosingRow>
      )}
      <TimelineOverlay axis={axis} isPlanRunning={isPlanRunning} nowMs={nowMs} crosshair={crosshair} />
    </div>
    </div>
    </ViewContext.Provider>
  )
}
