// Tells whether any of a component's tracked tasks is still running.
"use client"

import { useCallback, useState } from "react"

export function useBusyCount(): { busy: boolean; track: <T>(work: () => Promise<T>) => Promise<T> } {
  const [count, setCount] = useState(0)
  const track = useCallback(async <T,>(work: () => Promise<T>): Promise<T> => {
    setCount((current) => current + 1)
    try {
      return await work()
    } finally {
      setCount((current) => current - 1)
    }
  }, [])
  return { busy: count > 0, track }
}
