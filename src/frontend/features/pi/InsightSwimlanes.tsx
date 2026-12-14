// Swimlanes of one wave's agents on a shared time axis, grouped by role, for the Analytics tab's "Where the time went".
// - Each lane is a bar from `started` to `ended`; a running lane (`ended` null) reaches `now`, the answer's `at`
// - Lanes keep the answer's order (by started); roles appear in the order of their first lane
// - A lane opens its agent window (./agentWindow) when a window host exists, else it is inert
// - Own drawing: no plan-tree timeline bar existed on master to reuse; sized elements in ink tones (contract insights-ui)
"use client"

import type { ReactNode } from "react"
import type { AgentType } from "agent-factory/answers"
import type { InsightsLane } from "@/lib/domain/factoryInsights"
import { cn } from "@/lib/utils"
import type { OpenAgentWindow } from "./agentWindow"
import { formatDuration } from "./subagents"

const TICK_FRACTIONS = [0, 0.5, 1]
const DAY_MS = 24 * 60 * 60 * 1000
const LABEL_CLASS = "w-24 shrink-0 truncate font-sans text-[10px] text-ink-muted"
const FIGURE_CLASS = "w-16 shrink-0 text-right font-mono text-[12px] tabular-nums"

type TimeAxis = { startMs: number; endMs: number; toPercent: (timeMs: number) => number; formatTime: (timeMs: number) => string }
type LaneSpan = { lane: InsightsLane; startMs: number; endMs: number; isRunning: boolean }

/** One wave's lanes as bars on a clock-time axis; `now` (ISO) ends every running lane. */
export function InsightSwimlanes({ lanes, now, openAgentWindow }: {
  lanes: InsightsLane[]
  now: string
  openAgentWindow: OpenAgentWindow | null
}): ReactNode {
  const nowMs = Date.parse(now)
  const spans = lanes.map((lane) => laneSpan(lane, nowMs))
  const axis = timeAxis(spans)
  if (!axis) return <p className="font-sans text-[9px] text-ink-faint">No agents in this wave.</p>

  return (
    <figure aria-label="Swimlanes" className="flex flex-col gap-1">
      {groupByRole(spans).map(([role, roleSpans]) => (
        <div key={role} className="flex flex-col gap-0.5">
          <span className="font-sans text-[10px] text-ink-faint">{role}</span>
          <div className="flex flex-col gap-0.5 border-l border-divider pl-2">
            {roleSpans.map((span) => (
              <Lane key={span.lane.id} span={span} axis={axis} openAgentWindow={openAgentWindow} />
            ))}
          </div>
        </div>
      ))}
      <AxisTicks axis={axis} />
    </figure>
  )
}

function Lane({ span, axis, openAgentWindow }: { span: LaneSpan; axis: TimeAxis; openAgentWindow: OpenAgentWindow | null }) {
  const { lane, startMs, endMs, isRunning } = span
  const left = axis.toPercent(startMs)
  const width = axis.toPercent(endMs) - left
  const timeAtWork = lane.wallMs === null ? "unknown" : formatDuration(lane.wallMs)
  const description = `${lane.name}: ${axis.formatTime(startMs)} to ${isRunning ? "now, running" : axis.formatTime(endMs)}, ${timeAtWork} at work`
  const content = (
    <>
      <span className={LABEL_CLASS}>{lane.name}</span>
      <span className="relative h-3 min-w-0 flex-1">
        <span
          data-chart="lane"
          className={cn("absolute inset-y-0.5 min-w-0.5 rounded-sm", isRunning ? "bg-ink-faint" : "bg-ink-muted")}
          style={{ left: `${left}%`, width: `${width}%` }}
        />
      </span>
      <span className={cn(FIGURE_CLASS, lane.wallMs === null ? "font-sans text-ink-faint" : "text-ink")}>{timeAtWork}</span>
    </>
  )
  const lineClass = "flex w-full items-center gap-2"
  if (!openAgentWindow) return <div title={description} className={lineClass}>{content}</div>
  return (
    <button
      type="button"
      aria-label={`Open ${description}`}
      title={description}
      onClick={() => openAgentWindow(lane.id)}
      className={cn(lineClass, "rounded text-left hover:bg-hover focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-faint")}
    >
      {content}
    </button>
  )
}

function AxisTicks({ axis }: { axis: TimeAxis }) {
  const extentMs = axis.endMs - axis.startMs
  return (
    <div className="flex items-center gap-2 pl-2 font-mono text-[9px] tabular-nums text-ink-faint">
      <span className="w-24 shrink-0" />
      <div className="flex min-w-0 flex-1 justify-between">
        {TICK_FRACTIONS.map((fraction) => <span key={fraction}>{axis.formatTime(axis.startMs + fraction * extentMs)}</span>)}
      </div>
      <span className="w-16 shrink-0" />
    </div>
  )
}

function laneSpan(lane: InsightsLane, nowMs: number): LaneSpan {
  const isRunning = lane.ended === null
  return { lane, startMs: Date.parse(lane.started), endMs: isRunning ? nowMs : Date.parse(lane.ended!), isRunning }
}

/** The axis from the earliest start to the latest end; null without lanes. */
function timeAxis(spans: LaneSpan[]): TimeAxis | null {
  if (spans.length === 0) return null
  const startMs = Math.min(...spans.map((span) => span.startMs))
  const endMs = Math.max(...spans.map((span) => span.endMs))
  const extentMs = endMs - startMs
  const toPercent = (timeMs: number) => (extentMs === 0 ? 0 : ((timeMs - startMs) / extentMs) * 100)
  const formatTime = endMs - startMs > DAY_MS ? dateTime : clockTime
  return { startMs, endMs, toPercent, formatTime }
}

function groupByRole(spans: LaneSpan[]): [AgentType, LaneSpan[]][] {
  const groups = new Map<AgentType, LaneSpan[]>()
  for (const span of spans) groups.set(span.lane.role, [...(groups.get(span.lane.role) ?? []), span])
  return [...groups.entries()]
}

function clockTime(timeMs: number): string {
  return new Date(timeMs).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
}

/** Clock time with the date, for an axis that spans more than a day. */
function dateTime(timeMs: number): string {
  const date = new Date(timeMs).toLocaleDateString([], { month: "short", day: "numeric" })
  return `${date} ${clockTime(timeMs)}`
}
