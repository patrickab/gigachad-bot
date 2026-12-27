// The analytics page's context views (contract insights-metrics-ui): whether a role's context can be cache-optimised.
// - Per role: median uncached input, cache read and output tokens with the cache share; launch context composition;
//   tool-result input shares; then the orchestration overhead as figures
// - Every figure is the `insights` answer's `context`, `toolInput` and `overhead`; the one computation is summing the tools
//   beyond the named ones into an "other" segment, which the UI contract allows
// - A null figure reads NOT_RECORDED, so does a role's tool-input total (the answer gives none); an unknown part shows its raw name
// - Bars come from ./InsightCharts; WaveAnalytics places this view in its own section
"use client"

import type { ReactNode } from "react"
import {
  CONTEXT_PART_KINDS, type AgentType, type ContextPartKind, type OrchestrationOverhead, type RoleContext, type ToolInputShare,
} from "agent-factory/answers"
import { formatRecorded, formatShare, NOT_RECORDED, presentEntries, StackedBarChart, type StackedRow, type StackedSegment } from "./InsightCharts"
import { formatDuration, formatTokens } from "@/lib/domain/factory"

/** Tools named in a role's tool input bar; the rest are summed into one "other" segment. */
const NAMED_TOOLS = 3
/** Not a tool name, so a tool called "other" keeps its own segment. */
const OTHER_TOOLS_KEY = "(other tools)"
const LAUNCH_PART_LABELS: Record<ContextPartKind, string> = {
  systemPrompt: "system prompt",
  brief: "brief",
  map: "map",
  contracts: "contracts",
  other: "other",
}

interface ContextViewsProps {
  context: Partial<Record<AgentType, RoleContext>>
  toolInput: Partial<Record<AgentType, ToolInputShare[]>>
  overhead: OrchestrationOverhead
  isAllWaves: boolean
}

const formatChars = (chars: number): string => `${chars.toLocaleString("en-US")} chars`

export function ContextViews({ context, toolInput, overhead, isAllWaves }: ContextViewsProps): ReactNode {
  const roleContexts = presentEntries(context)
  const roleToolInputs = presentEntries(toolInput)
  const hasRoles = roleContexts.length > 0
  return (
    <div className="flex flex-col gap-3">
      {hasRoles && (
        <StackedBarChart
          title="Context per agent, median tokens"
          rows={roleContexts.map(tokenRow)}
          formatValue={formatTokens}
          note="figure: cache read share of input"
        />
      )}
      {hasRoles && <StackedBarChart title="Launch context" rows={roleContexts.map(launchRow)} formatValue={formatChars} />}
      {roleToolInputs.length > 0 && (
        <StackedBarChart
          title="Tool results in input"
          rows={roleToolInputs.map(toolInputRow)}
          formatValue={formatShare}
          note="estimated from characters; figure: tool-result tokens"
        />
      )}
      <OverheadFigures overhead={overhead} isAllWaves={isAllWaves} />
    </div>
  )
}

function tokenRow([role, roleContext]: [AgentType, RoleContext]): StackedRow {
  const medians = roleContext.medianPerAgent
  const segments = medians && [
    { key: "uncached", label: "uncached input", value: medians.uncached },
    { key: "cacheRead", label: "cache read", value: medians.cacheRead },
    { key: "output", label: "output", value: medians.output },
  ]
  return { key: role, label: role, segments, figure: formatRecorded(roleContext.cacheShare, formatShare) }
}

function launchRow([role, { launch }]: [AgentType, RoleContext]): StackedRow {
  const segments = launch && CONTEXT_PART_KINDS.map((part) => ({ key: part, label: LAUNCH_PART_LABELS[part], value: launch.chars[part] }))
  const figure = launch ? `${launch.launches} launches` : NOT_RECORDED
  return { key: role, label: role, segments, figure }
}

function toolInputRow([role, tools]: [AgentType, ToolInputShare[]]): StackedRow {
  const namedTools = tools.slice(0, NAMED_TOOLS)
  const otherTools = tools.slice(NAMED_TOOLS)
  const segments: StackedSegment[] = namedTools.map((tool) => ({ key: tool.tool, label: tool.tool, value: tool.share }))
  if (otherTools.length > 0) {
    const otherShare = otherTools.reduce((sum, tool) => sum + tool.share, 0)
    segments.push({ key: OTHER_TOOLS_KEY, label: "other", value: otherShare })
  }
  return { key: role, label: role, segments, figure: NOT_RECORDED }
}

function OverheadFigures({ overhead, isAllWaves }: { overhead: OrchestrationOverhead; isAllWaves: boolean }) {
  const firstTaskLabel = isAllWaves ? "Time to first task, median" : "Time to first task"
  return (
    <figure className="flex flex-col gap-1">
      <figcaption className="font-sans text-[12px] text-ink">Orchestration overhead</figcaption>
      <dl className="flex flex-col gap-0.5 border-l border-divider pl-2">
        <Figure label="Cost share" value={formatRecorded(overhead.costShare, formatShare)} detail={`output ${formatRecorded(overhead.outputShare, formatShare)}`} />
        <Figure label={firstTaskLabel} value={formatRecorded(overhead.firstTask.median, formatDuration)} />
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
