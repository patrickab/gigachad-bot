// Swimlanes of one wave's agents on a shared time axis, grouped by role, for the Analytics tab's "Where the time went".
// - Each lane is a bar from `startMs` to `endMs`, ms since the wave began (the `insights` answer's lanes); the axis runs from
//   the wave's start to the latest lane end
// - `endMs` null: the time at work is unknown, the lane is a tick at its start and its figure reads "unknown"
// - Lanes keep the answer's order; roles appear in the order of their first lane
// - A lane opens its agent window (./agentWindow) when a window host exists, else it is inert
// - The answer records no gate runs per wave: the gate lane reads "not recorded"
// - Own drawing in ink tones (contract insights-ui)
"use client"

import type { ReactNode } from "react"
import type { AgentType, InsightLane } from "agent-factory/answers"
import { cn } from "@/lib/utils"
import type { OpenAgentWindow } from "./agentWindow"
import { NOT_RECORDED } from "./InsightCharts"
import { formatDuration } from "@/lib/domain/factory"

const TICK_FRACTIONS = [0, 0.5, 1]
const LABEL_CLASS = "w-24 shrink-0 truncate font-sans text-[10px] text-ink-muted"
const FIGURE_CLASS = "w-16 shrink-0 text-right font-mono text-[12px] tabular-nums"

type TimeAxis = { endMs: number; toPercent: (offsetMs: number) => number }

/** One wave's lanes as bars on an axis of time since the wave began. */
export function InsightSwimlanes({ lanes, openAgentWindow }: { lanes: InsightLane[]; openAgentWindow: OpenAgentWindow | null }): ReactNode {
  if (lanes.length === 0) return <p className="font-sans text-[9px] text-ink-faint">No agents in this wave.</p>
  const axis = timeAxis(lanes)
  return (
    <figure aria-label="Swimlanes" className="flex flex-col gap-1">
      {groupByRole(lanes).map(([role, roleLanes]) => (
        <div key={role} className="flex flex-col gap-0.5">
          <span className="font-sans text-[10px] text-ink-faint">{role}</span>
          <div className="flex flex-col gap-0.5 border-l border-divider pl-2">
            {roleLanes.map((lane) => <Lane key={lane.agent} lane={lane} axis={axis} openAgentWindow={openAgentWindow} />)}
          </div>
        </div>
      ))}
      <div className="flex items-center gap-2 pl-2">
        <span className={LABEL_CLASS}>gate runs</span>
        <span className="font-sans text-[10px] text-ink-faint">{NOT_RECORDED}</span>
      </div>
      <AxisTicks axis={axis} />
    </figure>
  )
}

function Lane({ lane, axis, openAgentWindow }: { lane: InsightLane; axis: TimeAxis; openAgentWindow: OpenAgentWindow | null }) {
  const isKnown = lane.endMs !== null
  const left = axis.toPercent(lane.startMs)
  const width = isKnown ? axis.toPercent(lane.endMs!) - left : 0
  const timeAtWork = isKnown ? formatDuration(lane.endMs! - lane.startMs) : "unknown"
  const ending = isKnown ? `to +${formatDuration(lane.endMs!)}` : "end unknown"
  const description = `${lane.name}: +${formatDuration(lane.startMs)} ${ending}, ${timeAtWork}`
  const content = (
    <>
      <span className={LABEL_CLASS}>{lane.name}</span>
      <span className="relative h-3 min-w-0 flex-1">
        <span
          data-chart="lane"
          className={cn("absolute inset-y-0.5 min-w-0.5 rounded-sm", isKnown ? "bg-ink-muted" : "bg-ink-faint")}
          style={{ left: `${left}%`, width: `${width}%` }}
        />
      </span>
      <span className={cn(FIGURE_CLASS, isKnown ? "text-ink" : "font-sans text-ink-faint")}>{timeAtWork}</span>
    </>
  )
  const lineClass = "flex w-full items-center gap-2"
  if (!openAgentWindow) return <div title={description} className={lineClass}>{content}</div>
  return (
    <button
      type="button"
      aria-label={`Open ${description}`}
      title={description}
      onClick={() => openAgentWindow(lane.agent)}
      className={cn(lineClass, "rounded text-left hover:bg-hover focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-faint")}
    >
      {content}
    </button>
  )
}

function AxisTicks({ axis }: { axis: TimeAxis }) {
  return (
    <div className="flex items-center gap-2 pl-2 font-mono text-[9px] tabular-nums text-ink-faint">
      <span className="w-24 shrink-0" />
      <div className="flex min-w-0 flex-1 justify-between">
        {TICK_FRACTIONS.map((fraction) => <span key={fraction}>+{formatDuration(fraction * axis.endMs)}</span>)}
      </div>
      <span className="w-16 shrink-0" />
    </div>
  )
}

/** The axis from the wave's start to the latest known lane end (or start). */
function timeAxis(lanes: InsightLane[]): TimeAxis {
  const endMs = Math.max(...lanes.map((lane) => lane.endMs ?? lane.startMs))
  const toPercent = (offsetMs: number) => (endMs === 0 ? 0 : (offsetMs / endMs) * 100)
  return { endMs, toPercent }
}

function groupByRole(lanes: InsightLane[]): [AgentType, InsightLane[]][] {
  const groups = new Map<AgentType, InsightLane[]>()
  for (const lane of lanes) groups.set(lane.role, [...(groups.get(lane.role) ?? []), lane])
  return [...groups.entries()]
}
