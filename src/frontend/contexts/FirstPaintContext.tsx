// Lets a view show its content before it reads what stands beside it: under `ReadsAfterFirstPaint`, reads that ask
// `useAreReadsDue` wait for the view's first paint. Everywhere else they start at once.
"use client"

import { createContext, useContext, useEffect, useState, type ReactNode } from "react"

const AreReadsDueContext = createContext(true)

/** Whether a read that waits for the first paint may start. */
export const useAreReadsDue = () => useContext(AreReadsDueContext)

/**
 * Holds reads of `children` back until their first paint: those of `usePolling`, `useLoadWhile`, `useResourceOnMount`
 * and any effect that asks `useAreReadsDue`. Other reads start at once, so read what that paint shows with one of those.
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
