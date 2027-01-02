// Keeps an open chat current with other devices: reads it again once one of them wrote its file, never during a reply here.
"use client"

import { useEffect, useEffectEvent, useRef } from "react"
import { onChatChange } from "@/lib/client"

/** Call `catchUp` after another device changed the chat, once `isBusy` is over. One that rejects runs again after the next change or busy time. */
export function useChatChanges({ historyFile, isBusy, catchUp }: {
  historyFile: string | null
  isBusy: boolean
  catchUp: () => Promise<void>
}) {
  const isBehindRef = useRef(false)
  const catchUpIfBehind = useEffectEvent(() => {
    if (isBusy || !isBehindRef.current) return
    isBehindRef.current = false
    // The chat stays usable as it is: a save merges the other device's turns too
    catchUp().catch(() => { isBehindRef.current = true })
  })

  useEffect(() => {
    isBehindRef.current = false
    return onChatChange((changedFile) => {
      if (changedFile !== historyFile) return
      isBehindRef.current = true
      catchUpIfBehind()
    })
  }, [historyFile])

  useEffect(() => { catchUpIfBehind() }, [isBusy])
}
