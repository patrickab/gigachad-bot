// The subagents a thread started, ended ones included: each one's state and model, and its report on a press.
"use client"

import { useEffect, useState } from "react"
import { LoaderCircle, Users } from "lucide-react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { ErrorText } from "@/components/ui/ErrorText"
import { PillPopover, usePillPopover } from "@/components/ui/PillPopover"
import { StatusDot, type StatusTone } from "@/components/ui/StatusDot"
import { useThreadSelector } from "@/features/threads/useThread"
import { usePolling } from "@/hooks/usePolling"
import { useQuietResource, useResourceOnMount } from "@/hooks/useResource"
import { subagentReportResource, threadSubagentsResource, type LiveThreadState } from "@/lib/client"
import { codemodeScriptOf, type Subagent, type ThreadItem } from "@/lib/domain/threads"
import { baseName } from "@/lib/paths"

/** The app's tool; the factory's `mcp__factory__spawn_subagent` starts none of the listed ones. */
const SPAWN_TOOL = "mcp__gigachad__spawn_subagent"
const POLL_MS = 3_000
const QUIET_POLL_MS = 30_000
const NO_SUBAGENTS: readonly Subagent[] = []
const STATES: Record<Subagent["state"], { tone: StatusTone; label: string }> = {
  queued: { tone: "idle", label: "Queued" },
  running: { tone: "active", label: "Running" },
  completed: { tone: "done", label: "Finished" },
  failed: { tone: "error", label: "Failed" },
  cancelled: { tone: "idle", label: "Cancelled" },
}

const selectIsRunning = (state: LiveThreadState) => state.summary?.status === "running"
const isAtWork = ({ state }: Subagent) => state === "queued" || state === "running"

type ToolCallItem = Extract<ThreadItem, { kind: "toolCall" }>

/** A codemode script's calls show only once it ended, so the script's text has to tell. */
function isSpawnCall(item: ThreadItem): item is ToolCallItem {
  if (item.kind !== "toolCall") return false
  return item.toolName === SPAWN_TOOL || (codemodeScriptOf(item.toolName, item.args)?.includes(SPAWN_TOOL) ?? false)
}

const selectLatestSpawnCallId = (state: LiveThreadState) => state.thread.transcript.items.findLast(isSpawnCall)?.callId
const selectOpenSpawnCallCount = (state: LiveThreadState) =>
  state.thread.transcript.items.filter((item) => isSpawnCall(item) && !item.result).length

/** Oldest first. Read at once when a spawn call starts or ends, and polled fast only while one is open or a subagent works. */
export function useThreadSubagents(threadId: string): readonly Subagent[] {
  const resource = threadSubagentsResource(threadId)
  const subagents = useQuietResource(resource) ?? NO_SUBAGENTS
  const isThreadRunning = useThreadSelector(threadId, selectIsRunning)
  const latestSpawnCallId = useThreadSelector(threadId, selectLatestSpawnCallId)
  const openSpawnCallCount = useThreadSelector(threadId, selectOpenSpawnCallCount)
  // A call that never got its result stays open in the transcript, but runs no longer once the turn ended
  const isSpawning = isThreadRunning && openSpawnCallCount > 0
  const canChange = isSpawning || subagents.some(isAtWork)
  // Invalidated, not just loaded: a read under way may predate the subagent
  useEffect(() => {
    if (!document.hidden) resource.invalidate()
  }, [resource, latestSpawnCallId, openSpawnCallCount])
  usePolling((signal) => resource.load(signal).catch(() => {}), { intervalMs: canChange ? POLL_MS : QUIET_POLL_MS })
  return subagents
}

/** `1/3` while some work, `3` once all ended; nothing for a thread without subagents. */
export function SubagentsPopover({ threadId }: { threadId: string }) {
  const subagents = useThreadSubagents(threadId)
  const popover = usePillPopover()
  if (subagents.length === 0) return null
  const endedCount = subagents.filter((subagent) => !isAtWork(subagent)).length
  const isAnyAtWork = endedCount < subagents.length
  const Icon = isAnyAtWork ? LoaderCircle : Users
  return (
    <PillPopover
      popover={popover}
      triggerLabel={`${endedCount} of ${subagents.length} subagents ended`}
      triggerContent={<span className="flex items-center gap-1">
        <Icon size={11} aria-hidden="true" className={isAnyAtWork ? "animate-spin text-working" : undefined} />
        {isAnyAtWork ? `${endedCount}/${subagents.length}` : subagents.length}
      </span>}
      triggerClassName="h-6 px-1.5 text-xs tabular-nums text-ink-muted"
      label="Subagents"
      placement="below"
      align="center"
      portal="trigger"
      panelClassName="w-[36rem] max-w-[calc(100vw-1rem)] max-h-[min(70vh,40rem)] overflow-y-auto p-1.5"
    >
      <SubagentList threadId={threadId} subagents={subagents} />
    </PillPopover>
  )
}

/** Newest first. */
export function SubagentList({ threadId, subagents }: { threadId: string; subagents: readonly Subagent[] }) {
  const [openId, setOpenId] = useState<string | null>(null)
  return subagents.toReversed().map((subagent) => {
    const { id, title, model, state } = subagent
    const { tone, label } = STATES[state]
    const isOpen = id === openId
    const hasDetails = state === "completed" || state === "failed"
    return (
      <div key={id}>
        <button type="button" disabled={!hasDetails} aria-expanded={hasDetails ? isOpen : undefined} onClick={() => setOpenId(isOpen ? null : id)}
          className="flex w-full items-center gap-2 rounded px-1.5 py-1 text-left text-xs enabled:hover:bg-hover pointer-coarse:min-h-11">
          <StatusDot tone={tone} />
          <span className="min-w-0 flex-1 truncate text-ink">{title}</span>
          <span className="shrink-0 text-ink-muted">{baseName(model)}</span>
          <span className="w-16 shrink-0 text-right text-ink-faint">{label}</span>
        </button>
        {isOpen && <div className="px-6 py-2 text-sm">
          {state === "failed" ? <ErrorText>{subagent.error}</ErrorText> : <SubagentReport threadId={threadId} subagentId={id} />}
        </div>}
      </div>
    )
  })
}

function SubagentReport({ threadId, subagentId }: { threadId: string; subagentId: string }) {
  const { value: report, error } = useResourceOnMount(subagentReportResource(`${threadId}/${subagentId}`))
  if (error) return <ErrorText>{error}</ErrorText>
  return report === undefined ? null : <LaTeXMarkdown content={report.text} compact />
}
