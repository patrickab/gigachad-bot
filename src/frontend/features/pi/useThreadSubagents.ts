// The subagent roster's rows for one thread (contract thread-view, "Subagents"): `rowsFromThreadItems` of `subagents.ts`
// over the live transcript `features/threads` holds. Factory agents are no thread data and are not merged here.
// - Follows the items and whether a turn is in progress only, so a streamed delta does not re-render the view that holds it
import { useMemo } from "react"
import { useThreadSelector } from "@/features/threads/useThread"
import type { LiveThreadState } from "@/lib/client"
import { isTurnInProgress } from "@/lib/domain/threads"
import { rowsFromThreadItems, type SubagentRow } from "./subagents"

const selectItems = (state: LiveThreadState) => state.thread.transcript.items
const selectIsTurnInProgress = (state: LiveThreadState) => isTurnInProgress(state.thread.transcript.status)

/** Hold `threadId` live while mounted and answer its current subagent rows. */
export function useThreadSubagents(threadId: string): SubagentRow[] {
  const items = useThreadSelector(threadId, selectItems)
  const isInProgress = useThreadSelector(threadId, selectIsTurnInProgress)
  return useMemo(() => rowsFromThreadItems({ items, status: isInProgress ? "running" : "idle" }), [items, isInProgress])
}
