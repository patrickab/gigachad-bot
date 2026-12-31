// Loads while a condition holds and drops late answers.
"use client"

import { useEffect, useEffectEvent } from "react"
import { useAreReadsDue } from "@/contexts/FirstPaintContext"

/**
 * Run `load` each time `active` turns true (or `load` changes while active) and hand its result to `onValue`, or its failure to `onError`.
 *
 * - A result arriving after `active` turned false, `load` changed or the component unmounted is dropped
 * - `load` must be stable; `onValue` and `onError` may be inline
 * - Without `onError` a failure is ignored
 */
export function useLoadWhile<T>(active: boolean, load: () => Promise<T>, onValue: (value: T) => void, onError?: (cause: unknown) => void): void {
  const deliver = useEffectEvent(onValue)
  const fail = useEffectEvent((cause: unknown) => onError?.(cause))

  const isDue = useAreReadsDue() && active
  useEffect(() => {
    if (!isDue) return
    let cancelled = false
    load().then(
      (value) => { if (!cancelled) deliver(value) },
      (cause: unknown) => { if (!cancelled) fail(cause) },
    )
    return () => { cancelled = true }
  }, [isDue, load])
}
