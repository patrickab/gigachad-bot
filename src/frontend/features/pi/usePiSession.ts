"use client"

import { useEffect, useEffectEvent, useLayoutEffect, useMemo } from "react"
import { useTabVisible } from "@/contexts/TabContext"
import { useStore } from "@/hooks/useStore"
import { liveSession } from "./liveSession"
import type { Transcript } from "./transcript"

/** Hold session `sessionId` attached while mounted (`liveSession.ts`), seen while its tab is: its state and commands. */
export function usePiSession(sessionId: string, onOpenFile: (path: string) => void) {
  const live = liveSession(sessionId)
  const { btwThreads, ...state } = useStore(live.state)
  const openFile = useEffectEvent(onOpenFile)
  const isVisible = useTabVisible()

  // Before paint: a tab that turns visible shows its transcript current on its first frame
  useLayoutEffect(() => {
    if (!isVisible) return
    return live.show()
  }, [live, isVisible])

  useEffect(() => {
    const stopOpening = live.onOpenFile((path) => openFile(path))
    const release = live.attach()
    return () => {
      release()
      stopOpening()
    }
  }, [live])

  const btw = useMemo(() => ({
    threads: btwThreads,
    followUp: (id: string, question: string) => void live.send(`/btw-followup ${id} ${question}`, []),
    cancel: (id: string) => void live.send(`/btw-cancel ${id}`, []),
    dismiss: (id: string) => void live.send(`/btw-dismiss ${id}`, []),
  }), [btwThreads, live])

  return {
    ...state, btw, send: live.send, abort: live.abort, runBash: live.runBash,
    compact: live.compact, setModel: live.setModel, setThinking: live.setThinking, answerDialog: live.answerDialog,
    inspectSubagent: live.inspectSubagent, notify: live.notify,
  }
}

/** The session's transcript as `select` reads it. */
export function usePiTranscript<T = Transcript>(sessionId: string, select?: (transcript: Transcript) => T): T {
  return useStore(liveSession(sessionId).transcript, select)
}
