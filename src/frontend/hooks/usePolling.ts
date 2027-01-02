// Polling that pauses with the page, alone or on a timer its readers share, and whether the page is visible.
"use client"

import { useEffect, useEffectEvent, useRef, useSyncExternalStore } from "react"
import { useAreReadsDue } from "@/contexts/FirstPaintContext"
import { HUNG_REQUEST_MS } from "@/lib/client"

interface PollingOptions {
  /** Null stops polling. */
  intervalMs: number | null
  active?: boolean
  /** False: polling that becomes active waits `intervalMs` for its first run. A page showing again runs at once all the same. */
  runsOnActivation?: boolean
  /** Also run when the window regains focus. */
  refreshOnFocus?: boolean
  /** Otherwise polling pauses while the page is hidden. */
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

const sharedTimers = new Map<() => void, { timer: number; readerCount: number }>()

function joinSharedTimer(load: () => void, intervalMs: number): () => void {
  const shared = sharedTimers.get(load) ?? { timer: window.setInterval(load, intervalMs), readerCount: 0 }
  sharedTimers.set(load, shared)
  shared.readerCount += 1
  return () => {
    shared.readerCount -= 1
    if (shared.readerCount > 0) return
    window.clearInterval(shared.timer)
    sharedTimers.delete(load)
  }
}

/**
 * `usePolling` with one timer for all readers of `load`, which run it every `intervalMs` together.
 *
 * - Each reader also runs it when it mounts and when the page shows again
 * - `load` is the same function for all of them and shares a run under way itself
 */
export function useSharedPolling(load: () => void, intervalMs: number): void {
  const visible = usePageVisible()
  useEffect(() => {
    if (!visible) return
    load()
    return joinSharedTimer(load, intervalMs)
  }, [visible, load, intervalMs])
}

/**
 * Run `load` at once and then every `intervalMs`, never twice at the same time.
 *
 * - A run that hangs for `HUNG_REQUEST_MS` no longer holds back the next one
 * - Each start (activation, a new `intervalMs` or `restartKey`, the page showing again) begins with a run, even beside an earlier one still under way
 * - `load` gets a signal that aborts when polling stops, so a late result can be dropped
 * - `load` may be an inline closure: the latest one is called
 */
export function usePolling(load: (signal: AbortSignal) => Promise<unknown> | void, { intervalMs, active = true, runsOnActivation = true, refreshOnFocus = false, runWhileHidden = false, restartKey }: PollingOptions): void {
  const visible = usePageVisible()
  const onLoad = useEffectEvent(load)
  const polling = useAreReadsDue() && active && (runWhileHidden || visible)
  const isStartedSinceActivation = useRef(false)
  const isRunDueAtStart = useEffectEvent(() => runsOnActivation || isStartedSinceActivation.current)

  useEffect(() => {
    if (!active) isStartedSinceActivation.current = false
  }, [active])

  useEffect(() => {
    if (!polling || intervalMs === null) return
    const controller = new AbortController()
    let latestRun: { startedAtMs: number } | null = null
    const run = async () => {
      if (!runWhileHidden && document.hidden) return
      if (latestRun && Date.now() - latestRun.startedAtMs < HUNG_REQUEST_MS) return
      const current = { startedAtMs: Date.now() }
      latestRun = current
      try {
        await onLoad(controller.signal)
      } finally {
        if (latestRun === current) latestRun = null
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
