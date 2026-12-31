// The way from a chat to what waits for the user's answer, in the composer's row.
"use client"

import { useTabActive } from "@/contexts/TabContext"
import { useBriefings } from "@/features/threads/threadWorkspace"
import { useStore } from "@/hooks/useStore"
import { shownOverviews } from "./shownOverviews"
import { showSessionWork } from "./snapSessionLog"

/** How much waits for the user's answer while its list may be out of sight; a press shows it beside the chat. */
export function OpenCount({ threadId }: { threadId: string }) {
  const openCount = useBriefings(useTabActive())?.[threadId]?.openDecisions ?? 0
  const isOverview = useStore(shownOverviews, (shown) => shown[threadId] === true)
  if (openCount === 0 || isOverview) return null
  return <button type="button" onClick={() => showSessionWork()} className="mr-3 h-8 shrink-0 whitespace-nowrap text-xs tabular-nums text-ink-muted transition-colors hover:text-ink">{openCount} open</button>
}
