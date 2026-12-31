// The calm view a session opens on while something waits for the user: only that, on the blank background.
"use client"

import { useEffect, type MouseEvent } from "react"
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
 * The composer below is the chat's own, so an answer goes out from here: after a click on a control it gets the focus (`focusComposer`),
 * or Enter would press that control again instead of sending the answer or entering the chat.
 */
export function SessionOverview({ threadId, brainstormRef, column, paddingBottom, focusComposer }: { threadId: string; brainstormRef: BrainstormRef; column: HTMLElement | null; paddingBottom: number | string; focusComposer: () => void }) {
  const { width } = useElementSize(column)
  const isActive = useTabActive()
  const { value: log, error } = useSessionLog(threadId, isActive)
  const { failed } = useThreadSessionStatus(threadId)
  useEffect(() => {
    if (isActive) rightPanel.get()?.collapse()
  }, [isActive])
  const leaveClickedControl = (event: MouseEvent) => {
    const isByPointer = event.detail > 0
    const control = (event.target as Element).closest<HTMLElement>("button, a, [role=button]")
    if (!isByPointer || !control) return
    const isSelectingText = window.getSelection()?.isCollapsed === false
    // Enter then belongs to the page, which enters the chat too: the composer takes no focus until the chat is loaded, nor while text is selected
    control.blur()
    // The composer would take the selection along, so its text could not be copied
    if (!isSelectingText) focusComposer()
  }
  return (
    <div role="region" aria-label="Session overview" className="absolute inset-0 overflow-y-auto pt-14 scrollbar-thin" onClick={leaveClickedControl} style={{ paddingBottom }}>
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
