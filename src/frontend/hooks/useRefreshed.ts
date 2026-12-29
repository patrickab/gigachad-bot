// Polls a value that nothing reports changes of, keeping the last one while a read fails and saying why it failed.
"use client"

import { useState } from "react"
import { usePolling } from "@/hooks/usePolling"
import { errorMessage } from "@/lib/utils"

interface RefreshedOptions {
  intervalMs: number
  active: boolean
  /** A change reads again at once. */
  version?: number
  /** Also read when the window regains focus. */
  refreshOnFocus?: boolean
  /** The error text of a failure that names no reason. */
  fallback: string
}

/** Polls `read` while `active`. A failure keeps the earlier value of the same `key`; `error` is null once a read succeeds. */
export function useRefreshed<T>(key: string, read: (signal: AbortSignal) => Promise<T>, { intervalMs, active, version = 0, refreshOnFocus, fallback }: RefreshedOptions): { value: T | undefined; error: string | null } {
  const [held, setHeld] = useState<{ key: string; value?: T; error: string | null }>({ key, error: null })
  usePolling(async (signal) => {
    try {
      const value = await read(signal)
      if (!signal.aborted) setHeld({ key, value, error: null })
    } catch (cause) {
      if (!signal.aborted) setHeld((earlier) => ({ ...(earlier.key === key ? earlier : {}), key, error: errorMessage(cause, fallback) }))
    }
  }, { intervalMs, active, refreshOnFocus, restartKey: `${version}:${key}` })
  return held.key === key ? { value: held.value, error: held.error } : { value: undefined, error: null }
}
