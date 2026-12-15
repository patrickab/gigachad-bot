// The Analytics tab's context views (contract insights-metrics-ui): whether a role's context can be cache-optimised.
// - Per role: median uncached input, cache read and output tokens with the cache share; launch context composition;
//   tool-result input shares; then the orchestration overhead as figures
// - Every figure is the answer's `metrics` (contract factory-insights-metrics); the one computation is summing the tools
//   beyond the named ones into an "other" segment, which the UI contract allows
// - A null figure reads NOT_RECORDED; an unknown LaunchPart shows its raw name
// - Bars come from ./InsightCharts; WaveAnalytics places this view in its own section
"use client"

import type { ReactNode } from "react"
import type { ContextRole, InsightsMetrics, LaunchPart, Overhead, ToolInputRole } from "@/lib/domain/factoryInsights"
import type { OpenAgentWindow } from "./agentWindow"
import { formatRecorded, formatShare, NOT_RECORDED, StackedBarChart, type StackedRow, type StackedSegment } from "./InsightCharts"
import { formatDuration, formatTokens } from "./subagents"

/** Tools named in a role's tool input bar; the rest are summed into one "other" segment. */
const NAMED_TOOLS = 3
/** Not a tool name, so a tool called "other" keeps its own segment. */
const OTHER_TOOLS_KEY = "(other tools)"
const LAUNCH_PART_LABELS: Record<LaunchPart, string> = {
  systemPrompt: "system prompt",
  brief: "brief",
  map: "map",
  contracts: "contracts",
  other: "other",
}

interface ContextViewsProps {
  metrics: InsightsMetrics
  isAllWaves: boolean
  /** Unused: no context figure names an agent; part of the uniform view props. */
  openAgentWindow: OpenAgentWindow | null
}

const formatChars = (chars: number): string => `${chars.toLocaleString("en-US")} chars`

function launchPartLabel(part: string): string {
  return LAUNCH_PART_LABELS[part as LaunchPart] ?? part
}

export function ContextViews({ metrics, isAllWaves }: ContextViewsProps): ReactNode {
  const hasRoles = metrics.context.length > 0
  return (
    <div className="flex flex-col gap-3">
      {hasRoles && (
        <StackedBarChart
          title="Context per agent, median tokens"
          rows={metrics.context.map(tokenRow)}
          formatValue={formatTokens}
          note="figure: cache read share of input"
        />
      )}
      {hasRoles && <StackedBarChart title="Launch context" rows={metrics.context.map(launchRow)} formatValue={formatChars} />}
      {metrics.toolInput.length > 0 && (
        <StackedBarChart
          title="Tool results in input"
          rows={metrics.toolInput.map(toolInputRow)}
          formatValue={formatShare}
          note="estimated from characters; figure: tool-result tokens"
        />
      )}
      <OverheadFigures overhead={metrics.overhead} isAllWaves={isAllWaves} />
    </div>
  )
}

function tokenRow(context: ContextRole): StackedRow {
  const { medians } = context
  const segments = medians && [
    { key: "uncached", label: "uncached input", value: medians.uncached },
    { key: "cacheRead", label: "cache read", value: medians.cacheRead },
    { key: "output", label: "output", value: medians.output },
  ]
  return { key: context.role, label: context.role, segments, figure: formatRecorded(context.cacheShare, formatShare) }
}

function launchRow(context: ContextRole): StackedRow {
  const { launch } = context
  const segments = launch && Object.entries(launch.parts).map(([part, { chars }]) => ({ key: part, label: launchPartLabel(part), value: chars }))
  const figure = launch ? `${launch.agents} agents` : NOT_RECORDED
  return { key: context.role, label: context.role, segments, figure }
}

function toolInputRow(toolInput: ToolInputRole): StackedRow {
  const namedTools = toolInput.tools.slice(0, NAMED_TOOLS)
  const otherTools = toolInput.tools.slice(NAMED_TOOLS)
  const segments: StackedSegment[] = namedTools.map((tool) => ({ key: tool.tool, label: tool.tool, value: tool.share }))
  if (otherTools.length > 0) {
    const otherShare = otherTools.reduce((sum, tool) => sum + tool.share, 0)
    segments.push({ key: OTHER_TOOLS_KEY, label: "other", value: otherShare })
  }
  return { key: toolInput.role, label: toolInput.role, segments, figure: `~${formatTokens(toolInput.inTokens)}` }
}

function OverheadFigures({ overhead, isAllWaves }: { overhead: Overhead; isAllWaves: boolean }) {
  const firstTaskLabel = isAllWaves ? "Time to first task, median" : "Time to first task"
  return (
    <figure className="flex flex-col gap-1">
      <figcaption className="font-sans text-[12px] text-ink">Orchestration overhead</figcaption>
      <dl className="flex flex-col gap-0.5 border-l border-divider pl-2">
        <Figure label="Cost share" value={formatRecorded(overhead.costShare, formatShare)} detail={`output ${formatRecorded(overhead.outputShare, formatShare)}`} />
        <Figure label={firstTaskLabel} value={formatRecorded(overhead.firstTaskMs, formatDuration)} />
      </dl>
      <div className="font-sans text-[9px] text-ink-faint">orchestrators, architects and scouts</div>
    </figure>
  )
}

function Figure({ label, value, detail }: { label: string; value: string; detail?: string }) {
  const valueClass = value === NOT_RECORDED ? "font-sans text-ink-faint" : "font-mono tabular-nums text-ink"
  return (
    <div className="flex items-baseline gap-2">
      <dt className="min-w-0 flex-1 truncate font-sans text-[10px] text-ink-muted" title={label}>{label}</dt>
      <dd className={`text-[12px] ${valueClass}`}>{value}</dd>
      {detail !== undefined && <dd className="font-mono text-[10px] tabular-nums text-ink-faint">{detail}</dd>}
    </div>
  )
}
