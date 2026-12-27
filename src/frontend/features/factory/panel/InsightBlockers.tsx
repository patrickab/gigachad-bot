// What blocks the factory, for its analytics page: failed calls, waiting share per role and the error log (contract insights-metrics-ui).
// - Reads `failures`, `waiting` and `errors` of the `insights` answer; computes no figure, only formats and scales the answer's
//   shares onto bars (the error count is the length of its rows, which hold every event in scope)
// - `failures` or `errors` null (no tool-failure log or no recorded wave covers the scope) reads NOT_RECORDED
// - Unknown error kinds show their raw name; agent handles open their window through ./agentWindow, inert without a window host
// - Placed by WaveAnalytics inside its own sections: no section heading here
"use client"

import { useState, type ReactNode } from "react"
import type { AgentType, ErrorLog, ProviderEventKind, RoleWaiting, ToolFailures } from "agent-factory/answers"
import { cn } from "@/lib/utils"
import type { OpenAgentWindow } from "./agentWindow"
import { formatShare, labelOf, NOT_RECORDED, presentEntries } from "./InsightCharts"
import { formatDuration } from "@/lib/domain/factory"

const TOOLS_SHOWN_FIRST = 5
const TITLE = "font-sans text-[12px] text-ink"
const NOTE = "font-sans text-[9px] text-ink-faint"
const LABEL = "font-sans text-[10px] text-ink-muted"
const FIGURE = "font-mono text-[12px] tabular-nums text-ink"
const CELL = "whitespace-nowrap px-1.5 py-0.5 text-left font-sans text-[10px]"
const FIGURE_CELL = "whitespace-nowrap px-1.5 py-0.5 text-right font-mono text-[10px] tabular-nums"

const ERROR_KIND_LABELS: Record<ProviderEventKind, string> = {
  provider_error: "provider error",
  rate_limit: "rate limit",
  overload: "overload",
  retry: "retry",
  stop_reason: "stop reason",
  slow_response: "slow response",
}

const errorKindLabel = (kind: string): string => labelOf(ERROR_KIND_LABELS, kind)

/** Failed calls by tool and role, and the waiting share per role. */
export function BlockerViews({ failures, waiting, openAgentWindow }: {
  failures: ToolFailures[] | null
  waiting: Partial<Record<AgentType, RoleWaiting>>
  openAgentWindow: OpenAgentWindow | null
}): ReactNode {
  const roleWaiting = presentEntries(waiting)
  return (
    <>
      {failures === null ? <NotRecorded title="Failed calls" /> : failures.length > 0 && <FailedCallsTable failures={failures} />}
      {roleWaiting.length > 0 && <WaitingShares waiting={roleWaiting} openAgentWindow={openAgentWindow} />}
    </>
  )
}

function NotRecorded({ title }: { title: string }) {
  return (
    <div className="flex items-baseline gap-2">
      <span className={TITLE}>{title}</span>
      <span className="font-sans text-[12px] text-ink-faint">{NOT_RECORDED}</span>
    </div>
  )
}

function FailedCallsTable({ failures }: { failures: ToolFailures[] }) {
  const [isExpanded, setExpanded] = useState(false)
  const roles = [...new Set(failures.flatMap((tool) => presentEntries(tool.byRole).map(([role]) => role)))]
  const hiddenCount = failures.length - TOOLS_SHOWN_FIRST
  const shownTools = isExpanded ? failures : failures.slice(0, TOOLS_SHOWN_FIRST)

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
                <td className={FIGURE_CELL}>{tool.failures}</td>
                {roles.map((role) => <td key={role} className={cn(FIGURE_CELL, "text-ink-muted")}>{tool.byRole[role] ?? ""}</td>)}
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
      <span className={NOTE}>Counted from the tool-failure logs</span>
    </figure>
  )
}

function WaitingShares({ waiting, openAgentWindow }: { waiting: [AgentType, RoleWaiting][]; openAgentWindow: OpenAgentWindow | null }) {
  return (
    <figure className="flex flex-col gap-1">
      <figcaption className={TITLE}>Waiting share</figcaption>
      <div className="flex flex-col gap-1 border-l border-divider pl-2">
        {waiting.map(([role, roleWaiting]) => (
          <div key={role} className="flex flex-col gap-0.5">
            <WaitingBar role={role} waiting={roleWaiting} />
            {roleWaiting.top.length > 0 && (
              <ul className="flex flex-col pl-4">
                {roleWaiting.top.map((agent) => (
                  <li key={agent.agent}>
                    <AgentLink handle={agent.agent} name={agent.name} openAgentWindow={openAgentWindow}>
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

/** A share above 1 (waiting counted over overlapping sessions) fills the bar. */
function WaitingBar({ role, waiting }: { role: AgentType; waiting: RoleWaiting }) {
  const { share } = waiting
  const tooltip = `${formatDuration(waiting.waitingMs)} waiting of ${formatDuration(waiting.wallMs)}`
  return (
    <div className="flex items-center gap-2" title={tooltip}>
      <span className={cn(LABEL, "w-24 shrink-0 truncate")}>{role}</span>
      <div className="relative h-3 min-w-0 flex-1">
        {share !== null && (
          <div data-chart="bar" className="absolute inset-y-0.5 left-0 rounded-sm bg-ink-muted" style={{ width: `${Math.min(share, 1) * 100}%` }} />
        )}
      </div>
      <span className={cn("w-16 shrink-0 text-right", share !== null ? FIGURE : "font-sans text-[12px] text-ink-faint")}>
        {share !== null ? formatShare(share) : NOT_RECORDED}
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

/** The error log, collapsed: its summary counts by kind and provider, expanded it lists the events, oldest first. */
export function ErrorLogView({ errors, openAgentWindow }: { errors: ErrorLog | null; openAgentWindow: OpenAgentWindow | null }): ReactNode {
  if (errors === null) return <NotRecorded title="Errors" />
  return (
    <details className="flex flex-col gap-1">
      <summary className="cursor-pointer">
        <span className={TITLE}>Errors </span>
        <span className={FIGURE}>{errors.rows.length}</span>
        <ErrorCounts errors={errors} />
      </summary>
      <ErrorRows errors={errors} openAgentWindow={openAgentWindow} />
    </details>
  )
}

function ErrorCounts({ errors }: { errors: ErrorLog }) {
  const counts = [
    ...presentEntries(errors.byKind).map(([kind, count]) => ({ key: `kind:${kind}`, label: errorKindLabel(kind), count })),
    ...Object.entries(errors.byProvider).map(([provider, count]) => ({ key: `provider:${provider}`, label: provider, count })),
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
  return (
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
              <td className={CELL}><AgentLink handle={row.agent} name={row.agent} openAgentWindow={openAgentWindow} /></td>
              <td className={CELL}>{row.role}</td>
              <td className={CELL}>{row.model ?? ""}</td>
              <td className={CELL}>{row.provider ?? ""}</td>
              <td className={CELL}>{errorKindLabel(row.kind)}</td>
              <td className={cn(CELL, "whitespace-normal")}>{row.message}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

/** An ISO time as local date and time of day. */
function formatTime(at: string): string {
  return new Date(at).toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit" })
}
