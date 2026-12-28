// Polling that pauses with the page, and whether the page is visible.
"use client"

import { useEffect, useEffectEvent, useRef, useSyncExternalStore } from "react"

interface PollingOptions {
  /** Milliseconds between runs; null stops polling. */
  intervalMs: number | null
  active?: boolean
  /** False: polling that becomes active waits `intervalMs` for its first run. A page showing again runs at once all the same. */
  runsOnActivation?: boolean
  /** Also run when the window regains focus. */
  refreshOnFocus?: boolean
  /** Keep polling while the page is hidden; otherwise polling pauses and resumes with a run once the page shows again. */
  runWhileHidden?: boolean
  /** A change restarts polling with an immediate run. */
  restartKey?: string | number
}

function subscribeVisibility(onChange: () => void): () => void {
  document.addEventListener("visibilitychange", onChange)
  return () => document.removeEventListener("visibilitychange", onChange)
}

const pageVisible = () => document.visibilityState === "visible"

/** Whether the page is visible: not in a background browser tab or a minimized window. */
export function usePageVisible(): boolean {
  return useSyncExternalStore(subscribeVisibility, pageVisible, () => true)
}

/**
 * Run `load` at once and then every `intervalMs` while `active`, never twice at the same time.
 *
 * - A changed `intervalMs` or `restartKey` and the page showing again start anew with a run
 * - `load` gets a signal that aborts when polling stops or starts anew, so a late result can be dropped
 * - `load` may be an inline closure
 */
export function usePolling(load: (signal: AbortSignal) => Promise<unknown> | void, { intervalMs, active = true, runsOnActivation = true, refreshOnFocus = false, runWhileHidden = false, restartKey }: PollingOptions): void {
  const visible = usePageVisible()
  const onLoad = useEffectEvent(load)
  const polling = active && (runWhileHidden || visible)
  const isStartedSinceActivation = useRef(false)
  const isRunDueAtStart = useEffectEvent(() => runsOnActivation || isStartedSinceActivation.current)

  useEffect(() => {
    if (!active) isStartedSinceActivation.current = false
  }, [active])

  useEffect(() => {
    if (!polling || intervalMs === null) return
    const controller = new AbortController()
    let inFlight = false
    const run = async () => {
      if (inFlight || (!runWhileHidden && document.hidden)) return
      inFlight = true
      try {
        await onLoad(controller.signal)
      } finally {
        inFlight = false
      }
    }
    if (isRunDueAtStart()) void run()
    isStartedSinceActivation.current = true
    const timer = window.setInterval(() => void run(), intervalMs)
    const onFocus = () => void run()
    if (refreshOnFocus) window.addEventListener("focus", onFocus)
    return () => {
      controller.abort()
      window.clearInterval(timer)
      window.removeEventListener("focus", onFocus)
    }
  }, [polling, intervalMs, refreshOnFocus, runWhileHidden, restartKey])
}
