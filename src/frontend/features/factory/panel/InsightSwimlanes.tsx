// Swimlanes of one wave's agents as bars on a shared time axis since the wave began, grouped by role.
// A lane without an end is a tick that reads "unknown"; with a window host a lane opens its agent page.
"use client"

import type { ReactNode } from "react"
import type { AgentType, InsightLane } from "agent-factory/answers"
import { cn } from "@/lib/utils"
import type { OpenAgentWindow } from "./agentWindow"
import { CHART_LINE, ChartAxis, ChartLineCells, NOTE, UNKNOWN } from "./InsightCharts"
import { formatDuration } from "@/lib/domain/factory"

const TICK_FRACTIONS = [0, 0.5, 1]

type TimeAxis = { endMs: number; toPercent: (offsetMs: number) => number }

export function InsightSwimlanes({ lanes, openAgentWindow }: { lanes: InsightLane[]; openAgentWindow: OpenAgentWindow | null }): ReactNode {
  if (lanes.length === 0) return <p className={NOTE}>No agents in this wave.</p>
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
      <div className="pl-2">
        <ChartAxis ticks={TICK_FRACTIONS.map((fraction) => `+${formatDuration(fraction * axis.endMs)}`)} />
      </div>
    </figure>
  )
}

function Lane({ lane, axis, openAgentWindow }: { lane: InsightLane; axis: TimeAxis; openAgentWindow: OpenAgentWindow | null }) {
  const isKnown = lane.endMs !== null
  const left = axis.toPercent(lane.startMs)
  const width = isKnown ? axis.toPercent(lane.endMs!) - left : 0
  const timeAtWork = isKnown ? formatDuration(lane.endMs! - lane.startMs) : UNKNOWN
  const ending = isKnown ? `to +${formatDuration(lane.endMs!)}` : "end unknown"
  const description = `${lane.name}: +${formatDuration(lane.startMs)} ${ending}, ${timeAtWork}`
  const content = (
    <ChartLineCells label={lane.name} figure={timeAtWork}>
      <span
        data-chart="lane"
        className={cn("absolute inset-y-0.5 min-w-0.5 rounded-sm", isKnown ? "bg-ink-muted" : "bg-ink-faint")}
        style={{ left: `${left}%`, width: `${width}%` }}
      />
    </ChartLineCells>
  )
  if (!openAgentWindow) return <div role="group" aria-label={description} className={CHART_LINE}>{content}</div>
  return (
    <button
      type="button"
      aria-label={`Open ${description}`}
      onClick={() => openAgentWindow(lane.agent)}
      className={cn(CHART_LINE, "w-full rounded text-left hover:bg-hover")}
    >
      {content}
    </button>
  )
}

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
