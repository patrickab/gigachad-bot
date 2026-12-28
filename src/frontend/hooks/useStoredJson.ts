// A JSON value kept in `localStorage`.
"use client"

import { useCallback, useMemo } from "react"
import { useStoredString } from "@/hooks/useStoredString"
import { readStorage } from "@/lib/storage"

/** Undefined when `stored` is missing or malformed. */
function decode(stored: string | null): unknown {
  if (stored === null) return undefined
  try {
    return JSON.parse(stored)
  } catch {
    return undefined
  }
}

/**
 * JSON value under `key` in `localStorage`, kept in sync across components and tabs.
 *
 * - `parse` turns the decoded JSON (undefined when missing or malformed) into a `T`, which must survive `JSON.stringify`; it must be stable
 * - `update` applies to the stored value, so a write from another tab is not lost
 */
export function useStoredJson<T>(key: string, parse: (raw: unknown) => T): [T, (update: (latest: T) => T) => void] {
  const [stored, store] = useStoredString(key)
  const value = useMemo(() => parse(decode(stored)), [stored, parse])
  const update = useCallback((change: (latest: T) => T) => {
    store(JSON.stringify(change(parse(decode(readStorage(key))))))
  }, [key, parse, store])
  return [value, update]
}
