// Gives components the subagents an agent thread started, ended ones included, kept current while the list is shown.
"use client"

import { useEffect } from "react"
import { usePolling } from "@/hooks/usePolling"
import { useQuietResource } from "@/hooks/useResource"
import { threadSubagentsResource, type LiveThreadState } from "@/lib/client"
import { codemodeScriptOf, type Subagent, type ThreadItem } from "@/lib/domain/threads"
import { useThreadSelector } from "./useThread"

/** The app's tool; the factory's `mcp__factory__spawn_subagent` starts none of the listed ones. */
const SPAWN_TOOL = "mcp__gigachad__spawn_subagent"
const POLL_MS = 3_000
const QUIET_POLL_MS = 30_000
const NO_SUBAGENTS: readonly Subagent[] = []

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
