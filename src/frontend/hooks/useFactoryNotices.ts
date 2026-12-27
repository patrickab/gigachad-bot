// Binds a view's own read to the factory change notices of its topics (contract change-topics), for reads no other view shares.
// - A read several views share goes through `useFactoryRead` instead
// - Consumes `observeFactoryChanges`, whose reopened connection counts as a notice, and `pacedRuns` for the rest between runs
// - `read` handles its own failure: a rejection stays unhandled here, and the next run comes all the same
"use client"

import { useEffect, useEffectEvent, useRef } from "react"
import { useIsInFront } from "@/contexts/TabContext"
import { usePageVisible } from "@/hooks/usePolling"
import { NOTICE_REST_MS, observeFactoryChanges, pacedRuns, type FactoryTopic, type PacedRuns } from "@/lib/client"

/** The slow repeat of views of running work: a killed runner writes nothing, so no notice tells that its work stopped. */
export const RUNNING_FALLBACK_MS = 45_000

interface FactoryNoticesOptions {
  topics: readonly FactoryTopic[]
  /** Whether the view shows inside its tab, e.g. false for a folded panel; default true. */
  isShown?: boolean
  /** Repeat at this interval too, null (default) for never. */
  fallbackMs?: number | null
}

/**
 * Run `read` once when the reader becomes visible (page visible, app tab or view in front, `isShown`), then after each notice of
 * its topics, never twice at the same time.
 *
 * - `read` must return its promise: the next run waits for it
 * - Other topics cause one run, an equal list in a new array or another `fallbackMs` none
 * - The latest `read` is always called, so it may be an inline closure
 */
export function useFactoryNotices(
  read: () => Promise<unknown> | void,
  { topics, isShown = true, fallbackMs = null }: FactoryNoticesOptions,
): void {
  const isPageVisible = usePageVisible()
  const isInFront = useIsInFront()
  const isVisible = isPageVisible && isInFront && isShown
  const topicsKey = JSON.stringify(topics)
  const onRead = useEffectEvent(read)
  const runsRef = useRef<PacedRuns | null>(null)
  /** Settles with the read under way, which outlives the effect that started it. */
  const readingRef = useRef<Promise<void> | null>(null)

  useEffect(() => {
    if (!isVisible) return
    let isFollowing = true
    const startRead = () => {
      if (!isFollowing) return undefined
      const reading = onRead()
      if (!reading) return undefined
      const markSettled = () => { readingRef.current = null }
      readingRef.current = reading.then(markSettled, markSettled)
      return reading
    }
    const runs = pacedRuns(() => readingRef.current?.then(startRead) ?? startRead(), () => NOTICE_REST_MS)
    runsRef.current = runs
    // Answers nothing to the stream, which then adds no rest of its own
    const stopNotices = observeFactoryChanges(() => { void runs.ask() }, JSON.parse(topicsKey) as FactoryTopic[])
    void runs.ask()
    return () => {
      isFollowing = false
      stopNotices()
      runs.stop()
    }
  }, [isVisible, topicsKey])

  useEffect(() => {
    if (!isVisible || fallbackMs === null) return
    const timer = window.setInterval(() => void runsRef.current?.ask(), fallbackMs)
    return () => window.clearInterval(timer)
  }, [isVisible, fallbackMs])
}
