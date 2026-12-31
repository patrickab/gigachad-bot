// The news of a session on a card of its own, looking like an answer of the chat: it waits until the user closes it or writes, then it is history.
"use client"

import { useEffect, useState, type ReactNode } from "react"
import { TurnCard, TurnSurface } from "@gigachad/chat-ui"
import { History, X } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { IconButton } from "@/components/ui/IconButton"
import { LIBRARY_ICON_CLASS } from "@/components/ui/Library"
import { useTabActive } from "@/contexts/TabContext"
import { SessionNews } from "@/features/threads/SessionHistory"
import { useSessionRows } from "@/features/threads/threadSessions"
import { usePageVisible } from "@/hooks/usePolling"
import { useRefreshed } from "@/hooks/useRefreshed"
import { briefingsResource, fetchSessionLog, markReportsSeen } from "@/lib/client"
import type { SessionLogEntry } from "@/lib/domain/threads"
import { errorMessage } from "@/lib/utils"
import { showSessionLog } from "./snapSessionLog"

const REFRESH_MS = 3_000

/** Read anew while its tab is in front, and at once when `version` changes. */
export const useSessionLog = (threadId: string, version = 0) =>
  useRefreshed(threadId, (signal) => fetchSessionLog(threadId, signal), { intervalMs: REFRESH_MS, active: useTabActive(), version, fallback: "Could not read the session log" })

export function ReportCard({ label, children }: { label: string; children: ReactNode }) {
  return (
    <section aria-label={label} className="[&_.gc-turn]:m-0! [&_.gc-turn-surface]:mt-(--gc-turn-inset-margin)!">
      <TurnCard expanded>
        <TurnSurface>
          <div className="my-3.5 px-(--gc-turn-pad)">{children}</div>
        </TurnSurface>
      </TurnCard>
    </section>
  )
}

export function NewsCard({ threadId, reports }: { threadId: string; reports: SessionLogEntry[] }) {
  const row = useSessionRows().rows.find(({ key }) => key === threadId)
  const [closedAt, setClosedAt] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const newest = reports.at(0)?.at
  if (!newest || newest === closedAt) return null

  const close = async () => {
    setClosedAt(newest)
    try {
      await markReportsSeen(threadId, newest)
      setError(null)
    } catch (cause) {
      setClosedAt(null)
      setError(errorMessage(cause, "Could not close the news"))
      return
    }
    await briefingsResource.load().catch(() => {})
  }
  const actions = (
    <div className="-mr-1 -mt-1 flex shrink-0">
      {row && <IconButton icon={History} label="Session log" className={LIBRARY_ICON_CLASS} onClick={() => showSessionLog(row)} />}
      <IconButton icon={X} label="Close the news" className={LIBRARY_ICON_CLASS} onClick={() => void close()} />
    </div>
  )
  return (
    <ReportCard label="News">
      <SessionNews reports={reports} action={actions} />
      <ErrorText>{error}</ErrorText>
    </ReportCard>
  )
}

/** When the user came to this tab: what is reported under their eyes, the agent's reply tells already. */
export function useEnteredAt(): number {
  const isActive = useTabActive()
  const isPageVisible = usePageVisible()
  const isInView = isActive && isPageVisible
  const [enteredAt, setEnteredAt] = useState(() => Date.now())
  useEffect(() => {
    // Runs once it is in view again
    if (!isInView) return () => setEnteredAt(Date.now())
  }, [isInView])
  return enteredAt
}
