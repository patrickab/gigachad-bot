// What a thread's agent does right now, as one line above a composer: thinking, writing, the call it runs, a provider's
// retry, a compaction; with the time it takes once that is worth knowing. Nothing while the thread rests.
"use client"

import { StatusDot } from "@/components/ui/StatusDot"
import { formatDuration, getToolPreview } from "@/features/conversation/tools/format"
import { useNowMs } from "@/hooks/useNowMs"
import type { LiveThreadState, ThreadActivity } from "@/lib/client"
import { isRecord } from "@/lib/utils"
import { useThreadSelector } from "./useThread"

const SHOW_TIME_AFTER_MS = 3_000
const MAX_DETAIL_CHARS = 90

const selectActivity = (state: LiveThreadState) => state.thread.activity

/** The one call that runs, as `name preview`; a primitive, so the line follows its input without re-rendering for others. */
const selectRunningCall = ({ thread: { activity, toolCalls } }: LiveThreadState): string | null => {
  if (activity?.kind !== "tools" || activity.callIds.length !== 1) return null
  const call = toolCalls.get(activity.callIds[0])?.call
  if (!call) return null
  const preview = getToolPreview({ type: "toolCall", id: call.id, name: call.name, arguments: isRecord(call.input) ? call.input : {} })
  return `${toolName(call.name)} ${preview}`.trim()
}

/** The tool's own name: an MCP tool's without its server. */
function toolName(name: string): string {
  return name.startsWith("mcp__") ? name.split("__").slice(2).join("__") : name
}

function clip(text: string): string {
  const line = text.replace(/\s+/g, " ").trim()
  return line.length <= MAX_DETAIL_CHARS ? line : `${line.slice(0, MAX_DETAIL_CHARS)}…`
}

function activityText(activity: ThreadActivity, runningCall: string | null, now: number): string {
  switch (activity.kind) {
    case "waiting": return "Waiting for the model"
    case "thinking": return "Thinking"
    case "writing": return "Writing"
    case "compacting": return "Compacting the conversation"
    case "calling": return `Preparing ${toolName(activity.name)}`
    case "tools": return runningCall ? `Running ${clip(runningCall)}` : `Running ${activity.callIds.length} tools`
    case "retrying": {
      const seconds = Math.max(0, Math.ceil((Date.parse(activity.retryAt) - now) / 1000))
      const when = seconds > 0 ? `in ${seconds}s` : "now"
      return `The provider failed, retry ${activity.attempt} of ${activity.maxAttempts} ${when}: ${clip(activity.error)}`
    }
  }
}

export function ThreadActivityLine({ threadId, className }: { threadId: string; className?: string }) {
  const activity = useThreadSelector(threadId, selectActivity)
  const runningCall = useThreadSelector(threadId, selectRunningCall)
  const now = useNowMs(1_000, activity !== null)
  if (!activity) return null
  const elapsedMs = now - Date.parse(activity.since)
  const hasTime = activity.kind !== "retrying" && elapsedMs >= SHOW_TIME_AFTER_MS
  return (
    <p aria-label="Agent activity" className={className ?? "flex min-w-0 items-center gap-2 text-xs text-ink-muted"}>
      <StatusDot tone={activity.kind === "retrying" ? "error" : "active"} />
      <span className="truncate">{activityText(activity, runningCall, now)}</span>
      {hasTime && <span className="shrink-0 tabular-nums text-ink-faint">{formatDuration(Math.round(elapsedMs / 1000) * 1000)}</span>}
    </p>
  )
}
