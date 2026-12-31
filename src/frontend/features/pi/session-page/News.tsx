// The news of a session: what was reported since the user last wrote, until they close it.
"use client"

import { useState } from "react"
import { X } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { IconButton } from "@/components/ui/IconButton"
import { LIBRARY_ICON_CLASS } from "@/components/ui/Library"
import { SessionNews } from "@/features/threads/SessionHistory"
import { briefingsResource, markReportsSeen } from "@/lib/client"
import type { SessionLogEntry } from "@/lib/domain/threads"
import { errorMessage } from "@/lib/utils"

export function News({ threadId, reports, className }: { threadId: string; reports: SessionLogEntry[]; className?: string }) {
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
  return (
    <section aria-label="News" className={className}>
      <SessionNews reports={reports} action={<IconButton icon={X} label="Close the news" className={LIBRARY_ICON_CLASS} onClick={() => void close()} />} />
      <ErrorText>{error}</ErrorText>
    </section>
  )
}
