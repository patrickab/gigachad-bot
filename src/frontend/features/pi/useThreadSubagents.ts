// The subagent roster's rows for one thread (contract thread-view, "Subagents"): `rowsFromThreadItems` of `subagents.ts`
// over the live transcript `useThread` of `features/threads` holds. Factory agents are no thread data and are not merged here.
import { useMemo } from "react"
import { useThread } from "@/features/threads/useThread"
import { rowsFromThreadItems, type SubagentRow } from "./subagents"

/** Hold `threadId` live while mounted and answer its current subagent rows. */
export function useThreadSubagents(threadId: string): SubagentRow[] {
  const { transcript } = useThread(threadId)
  return useMemo(() => rowsFromThreadItems(transcript), [transcript])
}
