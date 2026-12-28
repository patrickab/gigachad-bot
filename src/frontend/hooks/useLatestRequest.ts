// Keeps the answer of an overtaken request from acting.
"use client"

import { useCallback, useRef } from "react"

/**
 * `run` hands a request's answer or failure to its callbacks unless a later `run` or `cancel` overtook it.
 *
 * `run` resolves whether `onResult` ran. Without `onFailure` it rejects with the request's failure, overtaken or not.
 */
export function useLatestRequest() {
  const latest = useRef(0)

  const run = useCallback(async <T>(request: Promise<T>, onResult: (value: T) => void, onFailure?: (cause: unknown) => void): Promise<boolean> => {
    const id = ++latest.current
    let value: T
    try {
      value = await request
    } catch (cause) {
      if (!onFailure) throw cause
      if (id === latest.current) onFailure(cause)
      return false
    }
    if (id !== latest.current) return false
    onResult(value)
    return true
  }, [])

  const cancel = useCallback(() => { latest.current++ }, [])

  return { run, cancel }
}
