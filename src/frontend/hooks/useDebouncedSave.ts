// Delays an action until its source goes quiet, and autosaves a value that way.
"use client"

import { useCallback, useEffect, useEffectEvent, useRef } from "react"

/**
 * Run the latest scheduled action once `delayMs` passed without another `schedule`, at the latest `maxWaitMs` after the first one waiting.
 *
 * - `flush()` runs a pending action now, `cancel()` drops it, `isPending()` tells whether one waits
 * - A pending action still runs after unmount, unless the owner cancels or flushes it in its own cleanup
 */
export function useDebouncedCall(delayMs: number, maxWaitMs?: number): { schedule: (action: () => void) => void; flush: () => void; cancel: () => void; isPending: () => boolean } {
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const pending = useRef<(() => void) | null>(null)
  const firstAt = useRef(0)

  // No cleanup here: it would run before the owner's and drop what that flushes
  const cancel = useCallback(() => {
    if (timer.current !== null) clearTimeout(timer.current)
    timer.current = null
    pending.current = null
  }, [])
  const flush = useCallback(() => {
    const action = pending.current
    cancel()
    action?.()
  }, [cancel])
  const schedule = useCallback((action: () => void) => {
    const now = Date.now()
    if (timer.current !== null) clearTimeout(timer.current)
    else firstAt.current = now
    pending.current = action
    const untilMax = maxWaitMs === undefined ? delayMs : Math.max(0, firstAt.current + maxWaitMs - now)
    timer.current = setTimeout(flush, Math.min(delayMs, untilMax))
  }, [flush, delayMs, maxWaitMs])

  const isPending = useCallback(() => pending.current !== null, [])

  return { schedule, flush, cancel, isPending }
}

/**
 * Autosave `value` once it has been quiet for `delayMs`, and once more on unmount, null saves nothing.
 * The returned `flush(force)` saves at once and hands `force` to `save`, which gets false from every autosave.
 */
export function useDebouncedSave<T>(value: T | null, save: (value: T, force: boolean) => void, delayMs: number): (force?: boolean) => void {
  const onSave = useEffectEvent(save)
  const { schedule, cancel } = useDebouncedCall(delayMs)

  useEffect(() => {
    if (value === null) return
    schedule(() => onSave(value, false))
    return cancel
  }, [value, schedule, cancel])

  const flush = (force = false) => {
    if (value !== null) save(value, force)
  }
  const flushOnUnmount = useEffectEvent(() => flush())
  useEffect(() => () => flushOnUnmount(), [])

  return flush
}
