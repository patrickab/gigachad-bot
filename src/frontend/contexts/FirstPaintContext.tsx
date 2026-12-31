// Lets a view show its content before it reads what stands beside it: under `ReadsAfterFirstPaint` the loading hooks wait
// for the view's first paint. Everywhere else they read at once.
"use client"

import { createContext, useContext, useEffect, useState, type ReactNode } from "react"

const AreReadsDueContext = createContext(true)

/** Whether a loading hook may start its read. */
export const useAreReadsDue = () => useContext(AreReadsDueContext)

/**
 * Holds the loading hooks of `children` back until their first paint. Read what that paint shows without these hooks.
 * After a press React runs effects before the paint, so a dozen requests started in them are waited for.
 */
export function ReadsAfterFirstPaint({ children }: { children: ReactNode }) {
  const [areReadsDue, setAreReadsDue] = useState(false)
  useEffect(() => {
    let timer: number | undefined
    const start = () => setAreReadsDue(true)
    const frame = requestAnimationFrame(() => { timer = window.setTimeout(start) })
    return () => {
      cancelAnimationFrame(frame)
      window.clearTimeout(timer)
    }
  }, [])
  return <AreReadsDueContext value={areReadsDue}>{children}</AreReadsDueContext>
}
