// The calm view a session opens on while something waits for the user: only that, on the blank background.
"use client"

import { useEffect } from "react"
import { rightPanel } from "@/components/ui/center"
import { ErrorText } from "@/components/ui/ErrorText"
import { Spinner } from "@/components/ui/Spinner"
import { useTabActive } from "@/contexts/TabContext"
import { newsOf } from "@/features/threads/sessionHistory"
import { useThreadSessionStatus } from "@/features/threads/threadSessions"
import { useElementSize } from "@/hooks/useElementSize"
import type { BrainstormRef } from "@/lib/domain/brainstorm"
import { News } from "./News"
import { OpenDecisions } from "./OpenDecisions"
import { useSessionLog } from "./useSessionLog"

/**
 * In place of the chat, as wide as its `column` and without a side panel, whose tabs stay.
 * The composer below is the chat's own, so an answer goes out from here.
 */
export function SessionOverview({ threadId, brainstormRef, column, paddingBottom }: { threadId: string; brainstormRef: BrainstormRef; column: HTMLElement | null; paddingBottom: number | string }) {
  const { width } = useElementSize(column)
  const isActive = useTabActive()
  const { value: log, error } = useSessionLog(threadId, isActive)
  const { failed } = useThreadSessionStatus(threadId)
  useEffect(() => {
    if (isActive) rightPanel.get()?.collapse()
  }, [isActive])
  return (
    <div role="region" aria-label="Session overview" className="absolute inset-0 overflow-y-auto pt-14 scrollbar-thin" style={{ paddingBottom }}>
      <div className="mx-auto px-[var(--gc-turn-side-margin)]" style={{ maxWidth: width || undefined }}>
        <ErrorText className="px-10 pb-2">{failed && "The last turn failed"}</ErrorText>
        <ErrorText className="px-10 pb-2">{error}</ErrorText>
        {!log && !error && <Spinner label="Loading the overview" />}
        {log && <News threadId={threadId} reports={newsOf(log)} className="px-10 py-3" />}
        {log && <OpenDecisions threadId={threadId} brainstormRef={brainstormRef} log={log} className="px-10 py-3" />}
      </div>
    </div>
  )
}
