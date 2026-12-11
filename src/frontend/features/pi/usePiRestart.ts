// Restart Pi: stop the session's Pi child and open the same session again in the same view, so it runs on a fresh child
// (the current extensions and factory release). Alt+R while the Pi tab is in front, or the top bar's Restart Pi.
// - A running turn is never closed: a notice says the restart waits for the turn to end
// - Order: `closePiSession`, the owner's `reopen` (`openPiSession` on the session file), then `liveSession.reattach`:
//   the host drops a session's clients when its child exits, so the view attaches to the new child itself
// - A failed close or reopen shows as an error notice; the session file is never touched
"use client"

import { useState } from "react"
import { closePiSession } from "@/lib/backend/api"
import { useEventListener } from "@/hooks/useEventListener"
import { errorMessage, isTerminalKeyEvent } from "@/lib/utils"
import { liveSession, type Notice } from "./liveSession"

export const RESTART_WAITS_FOR_TURN = "Restart Pi waits for the turn to end"

/** Alt+R alone: Ctrl+R and every other chord stay the browser's. */
function isRestartKey(event: KeyboardEvent): boolean {
  const isAltOnly = event.altKey && !event.ctrlKey && !event.shiftKey && !event.metaKey
  return isAltOnly && (event.code === "KeyR" || event.key.toLowerCase() === "r")
}

/**
 * The session's restart, bound to Alt+R while `active` (outside a terminal); a view without `reopen` has none.
 *
 * `restarting` holds from the close until the view attaches again, so the child's exit in between need not show.
 */
export function usePiRestart({ sessionId, reopen, running, notify, active }: {
  sessionId: string
  /** Opens the session again after the close, which starts its new child. */
  reopen: (() => Promise<unknown>) | undefined
  running: boolean
  notify: (text: string, tone: Notice["tone"]) => void
  active: boolean
}): { restart: () => Promise<void>; restarting: boolean } {
  const [restarting, setRestarting] = useState(false)

  const restart = async () => {
    if (!reopen || restarting) return
    if (running) return notify(RESTART_WAITS_FOR_TURN, "info")
    setRestarting(true)
    try {
      await closePiSession(sessionId)
      await reopen()
      liveSession(sessionId).reattach()
    } catch (reason) {
      notify(`Could not restart Pi: ${errorMessage(reason, "unknown error")}`, "error")
    } finally {
      setRestarting(false)
    }
  }

  // Capture phase so the shortcut wins over handlers inside focused editors
  useEventListener("window", "keydown", (event) => {
    if (!isRestartKey(event) || isTerminalKeyEvent(event)) return
    event.preventDefault()
    void restart()
  }, { active: active && reopen !== undefined, capture: true })

  return { restart, restarting }
}
