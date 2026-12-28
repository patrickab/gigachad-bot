// The audience window the presenter opens, and whether it is still open.
"use client"

import { useEffect, useRef, useState } from "react"
import { openPresentWindow, type PresentParams } from "./presentParams"

const CLOSED_POLL_MS = 1000

export type AudienceStatus = "closed" | "open" | "blocked"

export interface AudienceWindow {
  status: AudienceStatus
  /** Opens or focuses the window. Call from a click or key handler, browsers block popups otherwise. */
  open: () => void
}

export function useAudienceWindow(params: PresentParams): AudienceWindow {
  const windowRef = useRef<Window | null>(null)
  const [status, setStatus] = useState<AudienceStatus>("closed")

  useEffect(() => {
    if (status !== "open") return
    const timer = setInterval(() => {
      if (windowRef.current?.closed) setStatus("closed")
    }, CLOSED_POLL_MS)
    return () => clearInterval(timer)
  }, [status])

  const open = () => {
    if (windowRef.current && !windowRef.current.closed) {
      windowRef.current.focus()
      return
    }
    windowRef.current = openPresentWindow(params)
    setStatus(windowRef.current ? "open" : "blocked")
  }

  return { status, open }
}
