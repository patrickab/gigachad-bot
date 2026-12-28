// A value a component loads by key while it is mounted, for reads that no other view shares.
"use client"

import { useCallback, useState } from "react"
import { useLoadWhile } from "./useLoadWhile"

interface LoadedValue<T> {
  /** Undefined while it loads, after a failure and for a null key. */
  value: T | undefined
  /** Why the current read failed, else null. */
  error: unknown
  /** Read again; until then `value` is undefined, as for a new key. */
  reload: () => void
}

interface SettledRead<K, T> {
  key: K | null
  load: (key: K) => Promise<T>
  readNumber: number
  value?: T
  error: unknown
}

/** What `load(key)` resolves to, read again when `key` or `load` changes: pass a stable `load`. */
export function useLoaded<K, T>(key: K | null, load: (key: K) => Promise<T>): LoadedValue<T> {
  const [settled, setSettled] = useState<SettledRead<K, T> | null>(null)
  const [readNumber, setReadNumber] = useState(0)
  const reload = useCallback(() => setReadNumber((previous) => previous + 1), [])
  // Each read carries what it was started for: an answer delivered just after a change must not pass for the next read's
  const read = useCallback((): Promise<SettledRead<K, T>> => load(key as K).then(
    (value) => ({ key, load, readNumber, value, error: null }),
    (error: unknown) => ({ key, load, readNumber, error }),
  ), [key, load, readNumber])
  useLoadWhile(key !== null, read, setSettled)
  const isCurrent = settled !== null && Object.is(settled.key, key) && settled.load === load && settled.readNumber === readNumber
  return isCurrent ? { value: settled.value, error: settled.error, reload } : { value: undefined, error: null, reload }
}
