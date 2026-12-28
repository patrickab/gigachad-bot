// A plan card's tree: the plan's header and root row, its specification and minors branches, their tasks and agents.
// - Rows show task counts, and token figures or timeline bars, as chosen for every card by the user setting `plan_tree_view`
// - A specification's title opens it, an agent's row its page; a finished plan or branch starts closed
"use client"

import { createContext, useContext, useRef, useState, type ComponentProps, type CSSProperties, type PointerEvent, type ReactNode } from "react"
import { useUserSetting } from "@/lib/settings/userSettings"
import { createPortal } from "react-dom"
import { surfaceClass } from "@/components/ui/PillPopover"
import { ChartGantt, Hash } from "lucide-react"
import {
  ROOT_PLACEMENT, TREE_LABEL_TEXT, TREE_LINE_HEIGHT_PX as LINE_HEIGHT_PX, TREE_META_TEXT, TREE_ROW, TreeChevron, TreeLead, TreeMark,
  TreeMeta, childPlacement, textStartPx, type Placement, type TreeMetaColumn,
} from "@/components/ui/TreeGuides"
import type { GraphCommit } from "agent-factory/answers"
import type { BrainstormSpecification } from "@/lib/domain/brainstorm"
import { useNowMs } from "@/hooks/useNowMs"
import { StatusCardHead, type ListRowProps, type RowAction } from "@/components/ui/ListRow"
import { cn } from "@/lib/utils"
import { useAgentWindow } from "./agentWindow"
import type { PlanTree as PlanTreeModel, PlanTreeAgent, PlanTreeBranch, PlanTreeSummary, PlanTreeTask, TreeSpan, TreeStatus, TreeTokens } from "./planTree"
import { formatDuration, formatTokens } from "@/lib/domain/factory"

const NOW_TICK_MS = 1_000
const TALL_LINE_PX = 26
const BRANCH_TIMELINE_LINE_PX = 14
const LINE_STYLE: CSSProperties = { height: LINE_HEIGHT_PX }
// Task agents sit deepest: plan 0, branch 1, task 2, agent 3
const MAX_DEPTH = 3
const TIER_PX = 36
const ROLE_PX = 76
const LABEL_PX = textStartPx(MAX_DEPTH + 1) + TIER_PX + ROLE_PX
// As wide as "25/25" at 11 px
const COUNT_PX = 36
const TIMELINE_MIN_PX = 48
const FIGURE_COLUMNS: readonly TreeMetaColumn<"cached" | "uncached" | "output">[] = [
  { key: "cached", header: "cached", chars: 9 },
  { key: "uncached", header: "uncached", chars: 10 },
  { key: "output", header: "output", chars: 9 },
]
// Advance of one character of the 9 px monospace figure text (0.6 em)
const FIGURE_CHAR_PX = 5.4
const FIGURES_PX = Math.ceil(FIGURE_COLUMNS.reduce((sum, { chars }) => sum + chars, 0) * FIGURE_CHAR_PX) + 4
const ABSENT_FIGURE = "–"
const TIMELINE_INSET_PX = 6
const TIMELINE_LEFT_PX = LABEL_PX + TIMELINE_INSET_PX
type TreeView = "figures" | "timeline"
function useTreeView(): [TreeView, (view: TreeView) => void] {
  return useUserSetting("plan_tree_view")
}
const ViewContext = createContext<TreeView>("figures")
const figuresPx = (view: TreeView) => (view === "figures" ? FIGURES_PX : 0)
const gridColumns = (view: TreeView) => `${LABEL_PX}px minmax(${TIMELINE_MIN_PX}px, 1fr) ${figuresPx(view)}px`
const timelineRightPx = (view: TreeView) => figuresPx(view) + TIMELINE_INSET_PX
const MIN_TREE_WIDTH_PX = LABEL_PX + TIMELINE_MIN_PX + FIGURES_PX
// Every cell names its column, else auto-placement puts it in another's
const LABEL_COLUMN = 1
const TIMELINE_COLUMN = 2
const FIGURES_COLUMN = 3
const TEXT_COLUMNS = "1 / 3"
const TEXT_AND_FIGURES_COLUMNS = "1 / 4"

const MONO = "font-mono tabular-nums"
// Stays in sight while a narrow card scrolls its tree sideways
const IN_SIGHT_CLASS = "sticky left-0 min-w-0 max-w-[100cqw]"

interface TimeAxis { startMs: number; endMs: number }

function axisOf(span: TreeSpan | null, isPlanRunning: boolean, nowMs: number): TimeAxis | null {
  if (span === null) return null
  const endMs = isPlanRunning ? nowMs : (span.endedMs ?? nowMs)
  return { startMs: span.startedMs, endMs }
}

function axisPercent(axis: TimeAxis, ms: number): number {
  const lengthMs = Math.max(1, axis.endMs - axis.startMs)
  const percent = ((ms - axis.startMs) / lengthMs) * 100
  return Math.min(100, Math.max(0, percent))
}

function formatClock(ms: number): string {
  return new Date(ms).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
}

type LiveStatus = "running" | "landing"
const LIVE_MARKS: Record<LiveStatus, { className: string; label: string }> = {
  running: { className: "border-t-working", label: "Running" },
  landing: { className: "border-t-warning", label: "In review or merging" },
}
const isLive = (status: TreeStatus): status is LiveStatus => status in LIVE_MARKS

const STATUS_MARKS: Record<Exclude<TreeStatus, LiveStatus>, { glyph: string; className: string; label: string }> = {
  done: { glyph: "✓", className: "text-diff-added", label: "Done" },
  cancelled: { glyph: "✗", className: "text-ink-faint", label: "Cancelled" },
  blocked: { glyph: "!", className: "text-warning", label: "Blocked" },
  waiting: { glyph: "○", className: "text-ink-faint", label: "Waiting" },
}

function StatusMark({ status, depth, lineHeight }: { status: TreeStatus; depth: number; lineHeight: number }) {
  if (isLive(status)) {
    const { className, label } = LIVE_MARKS[status]
    return (
      <TreeMark depth={depth} lineHeight={lineHeight} label={label}>
        <span className={cn("h-2 w-2 animate-spin rounded-full border border-ink-faint motion-reduce:animate-none", className)} />
      </TreeMark>
    )
  }
  const { glyph, className, label } = STATUS_MARKS[status]
  return <TreeMark depth={depth} lineHeight={lineHeight} label={label} className={className}>{glyph}</TreeMark>
}

function Lead({ placement, status, lineHeight = LINE_HEIGHT_PX, ...props }: Omit<ComponentProps<typeof TreeLead>, "mark"> & { status: TreeStatus | null }) {
  const mark = status !== null && <StatusMark status={status} depth={placement.depth} lineHeight={lineHeight} />
  return <TreeLead placement={placement} mark={mark} lineHeight={lineHeight} {...props} />
}

const figureText = (value: number | null | undefined, format: (known: number) => string) =>
  value === null || value === undefined ? ABSENT_FIGURE : format(value)

function cachedTokens(tokens: TreeTokens | null): number | null {
  if (tokens === null || tokens.cacheRead === null || tokens.cacheWrite === null) return null
  return tokens.cacheRead + tokens.cacheWrite
}

// Uncached input stays small: a plain count, no unit
const formatCount = (count: number) => Math.round(count).toLocaleString("en-US")

function FigureValues({ tokens, lineHeight = LINE_HEIGHT_PX, gridRow }: { tokens: TreeTokens | null; lineHeight?: number; gridRow?: number }) {
  const view = useContext(ViewContext)
  if (view === "timeline") return null
  const texts = {
    cached: figureText(cachedTokens(tokens), formatTokens),
    uncached: figureText(tokens?.input, formatCount),
    output: figureText(tokens?.output, formatTokens),
  }
  return <TreeMeta columns={FIGURE_COLUMNS} texts={texts} cell="figures" style={{ height: lineHeight, gridColumn: FIGURES_COLUMN, gridRow }} />
}

function CardHeader({ title }: { title: ReactNode }) {
  const view = useContext(ViewContext)
  return (
    <div style={{ gridTemplateColumns: gridColumns(view), minHeight: TALL_LINE_PX }} className="grid w-full items-center">
      <div data-cell="title" style={{ gridColumn: TEXT_COLUMNS }} className={cn("pr-3", IN_SIGHT_CLASS)}>{title}</div>
      {view === "figures" && <TreeMeta columns={FIGURE_COLUMNS} cell="figure-header" style={{ gridColumn: FIGURES_COLUMN }} />}
    </div>
  )
}

export function useTreeViewAction(): RowAction {
  const [view, setView] = useTreeView()
  return view === "figures"
    ? { icon: ChartGantt, label: "Show timeline", onClick: () => setView("timeline") }
    : { icon: Hash, label: "Show figures", onClick: () => setView("figures") }
}

const ROW = cn(TREE_ROW, "grid items-start")

function RowFrame({ onClick, expanded, label, agentHandle, children }: {
  onClick?: () => void
  expanded?: boolean
  label?: string
  agentHandle?: string
  children: ReactNode
}) {
  const style: CSSProperties = { gridTemplateColumns: gridColumns(useContext(ViewContext)) }
  if (onClick === undefined) return <div data-row="" data-agent={agentHandle} style={style} className={ROW}>{children}</div>
  return (
    <button type="button" data-row="" data-agent={agentHandle} aria-expanded={expanded} aria-label={label} onClick={onClick} style={style} className={ROW}>
      {children}
    </button>
  )
}

function TimelineBar({ span, axis, nowMs, height = LINE_HEIGHT_PX, gridRow }: {
  span: TreeSpan | null
  axis: TimeAxis | null
  nowMs: number
  height?: number
  gridRow?: number
}) {
  const view = useContext(ViewContext)
  if (view === "figures") return null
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

function TaskCount({ summary }: { summary: PlanTreeSummary }) {
  return (
    <span data-cell="task-count" style={{ width: COUNT_PX }} className={cn(MONO, "shrink-0 text-[11px] text-ink-muted")}>
      {summary.tasksDone}/{summary.tasksTotal}
    </span>
  )
}

function SpanText({ summary, nowMs }: { summary: PlanTreeSummary; nowMs: number }) {
  const { span } = summary
  if (span === null) return null
  return (
    <span data-cell="span" className={cn(MONO, "shrink-0 whitespace-pre text-[9px] text-ink-faint")}>
      {formatClock(span.startedMs)} · {formatDuration((span.endedMs ?? nowMs) - span.startedMs)}
    </span>
  )
}

function OpenPoints({ summary }: { summary: PlanTreeSummary }) {
  if (summary.openPoints === 0) return null
  return <span className={cn(TREE_META_TEXT, "ml-auto shrink-0 text-ink-faint")}>{summary.openPoints} open</span>
}

function CommitLine({ commit }: { commit: GraphCommit }) {
  return (
    <span className="flex min-w-0 items-center gap-1.5">
      <span className={cn(MONO, "shrink-0 text-[9px] text-ink-faint")}>{commit.hash}</span>
      <span className={cn(TREE_LABEL_TEXT, "text-ink-muted")}>{commit.title}</span>
    </span>
  )
}

function WideText({ placement, children }: { placement: Placement; children: ReactNode }) {
  return (
    <span data-cell="text" style={{ ...LINE_STYLE, gridColumn: TEXT_AND_FIGURES_COLUMNS, paddingLeft: textStartPx(placement.depth + 1) }}
      className="flex min-w-0 items-center gap-1.5 pr-1">
      {children}
    </span>
  )
}

function TaskRows({ task, placement, axis, nowMs }: { task: PlanTreeTask; placement: Placement; axis: TimeAxis | null; nowMs: number }) {
  return (
    <>
      <RowFrame>
        <Lead placement={placement} status={task.status} hasChildrenShown={task.agents.length > 0} />
        <WideText placement={placement}>
          {task.commit && <span className={cn(MONO, "shrink-0 text-[9px] text-ink-faint")}>{task.commit.hash}</span>}
          <span className={cn(TREE_LABEL_TEXT, isLive(task.status) ? "text-ink" : "text-ink-muted")}>{task.title}</span>
        </WideText>
      </RowFrame>
      {task.agents.map((agent, index) => (
        <AgentRow key={agent.handle} agent={agent} placement={childPlacement(placement, index === task.agents.length - 1)} axis={axis} nowMs={nowMs} />
      ))}
    </>
  )
}

function ClosingRow({ placement, children }: { placement: Placement; children: ReactNode }) {
  return (
    <RowFrame>
      <Lead placement={placement} status={null} />
      <WideText placement={placement}>{children}</WideText>
    </RowFrame>
  )
}

const BRANCH_TITLE = "min-w-0 truncate font-sans text-[13px] font-medium text-ink-muted"
const CONVENTIONAL_TITLE = /^(\w+)(?:\(([^)]+)\))?!?:\s+(.*)$/

function branchTitleParts(branch: PlanTreeBranch): { tag: string | null; text: string; isMinors: boolean } {
  if (branch.kind === "minors") return { tag: null, text: "minor findings", isMinors: true }
  return { ...conventionalParts(branch.title), isMinors: false }
}

function conventionalParts(title: string): { tag: string | null; text: string } {
  const match = CONVENTIONAL_TITLE.exec(title)
  return match === null ? { tag: null, text: title } : { tag: match[2] ?? match[1], text: match[3] }
}

function TitleTag({ tag }: { tag: string }) {
  return <span className={cn(MONO, "shrink-0 rounded bg-hover px-1 text-[9px] leading-[14px] text-ink-faint")}>{tag}</span>
}

/** A conventional commit title with its scope, else its type, as a tag. */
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

/** Shows the whole title in a hover card while it is cut off. */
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
  // Portalled, else the tree's horizontal scroll clips it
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
  const titleParts = branchTitleParts(branch)
  const titleClass = titleParts.isMinors ? "font-normal text-ink-faint" : undefined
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
      <RowFrame onClick={isTitleOpenable ? undefined : onToggle} expanded={isTitleOpenable ? undefined : isOpen}>
        <Lead placement={placement} status={branch.status} hasChildrenShown={isOpen && childCount > 0} chevron={chevron}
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
        <TimelineBar span={branch.summary.span} axis={axis} nowMs={nowMs} height={BRANCH_TIMELINE_LINE_PX} gridRow={2} />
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
              <span className={cn(TREE_LABEL_TEXT, "text-ink-faint")}>merged into {planTitle}</span>
            </ClosingRow>
          )}
        </>
      )}
    </>
  )
}

interface Crosshair { fraction: number; rowTopPx: number }

function TimelineOverlay({ axis, isPlanRunning, nowMs, crosshair }: { axis: TimeAxis | null; isPlanRunning: boolean; nowMs: number; crosshair: Crosshair | null }) {
  const view = useContext(ViewContext)
  if (axis === null || view === "figures") return null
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

export function PlanTree({ tree, unloadedPart, planTitle, planHeader, planHeaderEditor, belowPlanRow, onOpenSpecification }: {
  tree: PlanTreeModel
  // Mounted only while the plan is open
  unloadedPart?: ReactNode
  planTitle: string
  planHeader: Omit<ListRowProps, "className">
  planHeaderEditor?: ReactNode
  belowPlanRow?: ReactNode
  onOpenSpecification?: (specification: BrainstormSpecification) => void
}) {
  const isPlanRunning = isLive(tree.status)
  const hasRunningAgent = tree.summary.span?.endedMs === null
  const nowMs = useNowMs(NOW_TICK_MS, isPlanRunning || hasRunningAgent)
  const axis = axisOf(tree.summary.span, isPlanRunning, nowMs)
  const [openOverrides, setOpenOverrides] = useState<ReadonlyMap<string, boolean>>(new Map())
  const [crosshair, setCrosshair] = useState<Crosshair | null>(null)
  const [view] = useTreeView()
  const [planOpenOverride, setPlanOpenOverride] = useState<boolean | null>(null)
  const isPlanOpen = planOpenOverride ?? tree.status !== "done"

  const isBranchOpen = (branch: PlanTreeBranch) => openOverrides.get(branch.id) ?? branch.status !== "done"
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
  return (
    <ViewContext.Provider value={view}>
    <div className="overflow-x-auto @container">
    <div aria-label={planTitle} className="relative" style={{ minWidth: MIN_TREE_WIDTH_PX }} onPointerMove={trackPointer} onPointerLeave={() => setCrosshair(null)}>
      <CardHeader title={planHeaderEditor ?? <StatusCardHead {...planHeader} />} />
      {belowPlanRow !== undefined && <div className={cn("flex flex-col gap-0.5 py-0.5", IN_SIGHT_CLASS)}>{belowPlanRow}</div>}
      <RowFrame onClick={hasChildren ? () => setPlanOpenOverride(!isPlanOpen) : undefined} expanded={hasChildren ? isPlanOpen : undefined}
        label={hasChildren ? `${isPlanOpen ? "Collapse" : "Expand"} ${planTitle}` : undefined}>
        <Lead placement={ROOT_PLACEMENT} status={tree.status} hasChildrenShown={isPlanOpen && childCount > 0} chevron={planChevron} lineHeight={TALL_LINE_PX} />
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
