// What blocks the factory, for the Analytics tab: failed calls, waiting share per role and the error log (contract insights-metrics-ui).
// - Reads `metrics.failedCalls`, `metrics.waiting` and `metrics.errors` of the insights answer (contract factory-insights-metrics);
//   computes no figure, only formats and scales the answer's shares onto bars
// - A null figure reads NOT_RECORDED; an error log with total 0 while no wave of the scope is recorded reads NOT_RECORDED too
// - Unknown error kinds show their raw name; agent handles open their window through ./agentWindow, inert without a window host
// - Placed by WaveAnalytics inside its own sections: no section heading here
"use client"

import { useState, type ReactNode } from "react"
import type { AgentType } from "agent-factory/answers"
import type { ErrorKind, ErrorLog, FailedCalls, InsightsMetrics, WaitingRole } from "@/lib/domain/factoryInsights"
import { cn } from "@/lib/utils"
import type { OpenAgentWindow } from "./agentWindow"
import { formatShare, NOT_RECORDED } from "./InsightCharts"
import { formatDuration } from "./subagents"

interface ViewProps { metrics: InsightsMetrics; isAllWaves: boolean; openAgentWindow: OpenAgentWindow | null }

const TOOLS_SHOWN_FIRST = 5
const TITLE = "font-sans text-[12px] text-ink"
const NOTE = "font-sans text-[9px] text-ink-faint"
const LABEL = "font-sans text-[10px] text-ink-muted"
const FIGURE = "font-mono text-[12px] tabular-nums text-ink"
const CELL = "whitespace-nowrap px-1.5 py-0.5 text-left font-sans text-[10px]"
const FIGURE_CELL = "whitespace-nowrap px-1.5 py-0.5 text-right font-mono text-[10px] tabular-nums"

const SOURCE_NOTES: Record<FailedCalls["source"], string> = {
  tables: "Counted from the kept agent tables",
  log: "Counted from the tool-failure log",
}

const ERROR_KIND_LABELS: Record<ErrorKind, string> = {
  providerError: "provider error",
  rateLimit: "rate limit",
  overload: "overload",
  retry: "retry",
  stopReason: "stop reason",
  slowResponse: "slow response",
}

/** An error kind's label; an unknown kind keeps its raw name. */
function errorKindLabel(kind: string): string {
  return ERROR_KIND_LABELS[kind as ErrorKind] ?? kind
}

/** Failed calls by tool and role, and the waiting share per role. */
export function BlockerViews({ metrics, openAgentWindow }: ViewProps): ReactNode {
  return (
    <>
      {metrics.failedCalls.tools.length > 0 && <FailedCallsTable failedCalls={metrics.failedCalls} />}
      {metrics.waiting.length > 0 && <WaitingShares waiting={metrics.waiting} openAgentWindow={openAgentWindow} />}
    </>
  )
}

function FailedCallsTable({ failedCalls }: { failedCalls: FailedCalls }) {
  const [isExpanded, setExpanded] = useState(false)
  const roles = [...new Set(failedCalls.tools.flatMap((tool) => tool.byRole.map((entry) => entry.role)))]
  const hiddenCount = failedCalls.tools.length - TOOLS_SHOWN_FIRST
  const shownTools = isExpanded ? failedCalls.tools : failedCalls.tools.slice(0, TOOLS_SHOWN_FIRST)
  const countOf = (tool: FailedCalls["tools"][number], role: AgentType) => tool.byRole.find((entry) => entry.role === role)?.count

  return (
    <figure className="flex flex-col gap-1">
      <figcaption className={TITLE}>Failed calls</figcaption>
      <div className="overflow-x-auto">
        <table aria-label="Failed calls" className="text-ink">
          <thead className="text-ink-faint">
            <tr>
              <th className={CELL}>tool</th>
              <th className={cn(CELL, "text-right")}>total</th>
              {roles.map((role) => <th key={role} className={cn(CELL, "text-right")}>{role}</th>)}
            </tr>
          </thead>
          <tbody>
            {shownTools.map((tool) => (
              <tr key={tool.tool}>
                <td className={CELL}>{tool.tool}</td>
                <td className={FIGURE_CELL}>{tool.total}</td>
                {roles.map((role) => <td key={role} className={cn(FIGURE_CELL, "text-ink-muted")}>{countOf(tool, role) ?? ""}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {hiddenCount > 0 && (
        <button
          type="button"
          aria-expanded={isExpanded}
          onClick={() => setExpanded((wasExpanded) => !wasExpanded)}
          className="self-start rounded px-1 font-sans text-[10px] text-ink-faint hover:bg-hover"
        >
          {isExpanded ? "Show fewer tools" : `Show ${hiddenCount} more tools`}
        </button>
      )}
      <span className={NOTE}>{SOURCE_NOTES[failedCalls.source] ?? failedCalls.source}</span>
    </figure>
  )
}

function WaitingShares({ waiting, openAgentWindow }: { waiting: WaitingRole[]; openAgentWindow: OpenAgentWindow | null }) {
  return (
    <figure className="flex flex-col gap-1">
      <figcaption className={TITLE}>Waiting share</figcaption>
      <div className="flex flex-col gap-1 border-l border-divider pl-2">
        {waiting.map((role) => (
          <div key={role.role} className="flex flex-col gap-0.5">
            <WaitingBar role={role} />
            {role.top.length > 0 && (
              <ul className="flex flex-col pl-4">
                {role.top.map((agent) => (
                  <li key={agent.id}>
                    <AgentLink handle={agent.id} name={agent.name} openAgentWindow={openAgentWindow}>
                      <span className="font-mono text-[10px] tabular-nums text-ink-muted">
                        {" "}{formatShare(agent.share)} · {formatDuration(agent.waitingMs)}
                      </span>
                    </AgentLink>
                  </li>
                ))}
              </ul>
            )}
          </div>
        ))}
      </div>
    </figure>
  )
}

function WaitingBar({ role }: { role: WaitingRole }) {
  const isRecorded = role.share !== null
  const tooltip = role.waitingMs !== null && role.wallMs !== null
    ? `${formatDuration(role.waitingMs)} waiting of ${formatDuration(role.wallMs)}`
    : undefined
  return (
    <div className="flex items-center gap-2" title={tooltip}>
      <span className={cn(LABEL, "w-24 shrink-0 truncate")}>{role.role}</span>
      <div className="relative h-3 min-w-0 flex-1">
        {isRecorded && (
          <div data-chart="bar" className="absolute inset-y-0.5 left-0 rounded-sm bg-ink-muted" style={{ width: `${role.share! * 100}%` }} />
        )}
      </div>
      <span className={cn("w-16 shrink-0 text-right", isRecorded ? FIGURE : "font-sans text-[12px] text-ink-faint")}>
        {isRecorded ? formatShare(role.share!) : NOT_RECORDED}
      </span>
    </div>
  )
}

function AgentLink({ handle, name, openAgentWindow, children }: {
  handle: string
  name: string
  openAgentWindow: OpenAgentWindow | null
  children?: ReactNode
}) {
  const content = (
    <>
      <span className="font-sans text-[10px] text-ink">{name}</span>
      {children}
    </>
  )
  if (!openAgentWindow) return <span>{content}</span>
  return (
    <button type="button" onClick={() => openAgentWindow(handle)} className="rounded px-1 text-left hover:bg-hover">
      {content}
    </button>
  )
}

/** The error log, collapsed: its summary counts by kind and provider, expanded it lists the newest events. */
export function ErrorLogView({ metrics, openAgentWindow }: ViewProps): ReactNode {
  const { errors, coverage } = metrics
  const isRecorded = errors.total > 0 || coverage.recorded > 0
  if (!isRecorded) {
    return (
      <div className="flex items-baseline gap-2">
        <span className={TITLE}>Errors</span>
        <span className="font-sans text-[12px] text-ink-faint">{NOT_RECORDED}</span>
      </div>
    )
  }
  return (
    <details className="flex flex-col gap-1">
      <summary className="cursor-pointer">
        <span className={TITLE}>Errors </span>
        <span className={FIGURE}>{errors.total}</span>
        <ErrorCounts errors={errors} />
      </summary>
      <ErrorRows errors={errors} openAgentWindow={openAgentWindow} />
    </details>
  )
}

function ErrorCounts({ errors }: { errors: ErrorLog }) {
  const counts = [
    ...errors.byKind.map((entry) => ({ key: `kind:${entry.kind}`, label: errorKindLabel(entry.kind), count: entry.count })),
    ...errors.byProvider.map((entry) => ({ key: `provider:${entry.provider}`, label: entry.provider, count: entry.count })),
  ]
  if (counts.length === 0) return null
  return (
    <span className="flex flex-wrap gap-x-2 pl-4">
      {counts.map((entry) => (
        <span key={entry.key} className={LABEL}>
          {entry.label} <span className="font-mono tabular-nums text-ink">{entry.count}</span>
        </span>
      ))}
    </span>
  )
}

function ErrorRows({ errors, openAgentWindow }: { errors: ErrorLog; openAgentWindow: OpenAgentWindow | null }) {
  if (errors.rows.length === 0) return null
  const isTruncated = errors.total > errors.rows.length
  return (
    <>
      <div className="overflow-x-auto">
        <table aria-label="Errors" className="text-ink">
          <thead className="text-ink-faint">
            <tr>
              {["time", "agent", "role", "model", "provider", "kind", "message"].map((column) => (
                <th key={column} className={CELL}>{column}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {errors.rows.map((row, index) => (
              <tr key={`${row.at}:${index}`}>
                <td className={cn(FIGURE_CELL, "text-left")}>{formatTime(row.at)}</td>
                <td className={CELL}>
                  {row.agent === null
                    ? ""
                    : <AgentLink handle={row.agent} name={row.name ?? row.agent} openAgentWindow={openAgentWindow} />}
                </td>
                <td className={CELL}>{row.role ?? ""}</td>
                <td className={CELL}>{row.model}</td>
                <td className={CELL}>{row.provider}</td>
                <td className={CELL}>{errorKindLabel(row.kind)}</td>
                <td className={cn(CELL, "whitespace-normal")}>{row.message}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {isTruncated && <span className={NOTE}>The newest {errors.rows.length} of {errors.total} events</span>}
    </>
  )
}

/** An ISO time as local date and time of day. */
function formatTime(at: string): string {
  return new Date(at).toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit" })
}
