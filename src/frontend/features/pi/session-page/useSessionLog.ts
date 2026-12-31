// The reports and decisions of a session, kept current.
"use client"

import { useBriefings } from "@/features/threads/threadWorkspace"
import { useRefreshed } from "@/hooks/useRefreshed"
import { fetchSessionLog } from "@/lib/client"

const REFRESH_MS = 3_000

/** Read anew while `isActive`, and at once when a message settled a decision. */
export function useSessionLog(threadId: string, isActive: boolean) {
  const openCount = useBriefings(isActive)?.[threadId]?.openDecisions ?? 0
  return useRefreshed(threadId, (signal) => fetchSessionLog(threadId, signal), { intervalMs: REFRESH_MS, active: isActive, version: openCount, fallback: "Could not read the session log" })
}
