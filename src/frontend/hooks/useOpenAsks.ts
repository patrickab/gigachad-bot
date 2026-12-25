// The open decision asks (contract decision-asks-api), one shared read for every view of them: the factory panel's inbox and
// the phone's list. Asks are not pushed, so they are polled, only while a view is visible: page, app tab and `isShown`.
// - One visible view at a time polls (`usePolling`); a view joining it reads at once
// - A failed read keeps the asks shown
// - An answered ask is filtered from every later answer, so a read begun before the answer cannot bring it back
"use client"

import { useEffect, useState, useSyncExternalStore } from "react"
import { useTabActive } from "@/contexts/TabContext"
import { usePageVisible, usePolling } from "@/hooks/usePolling"
import { createResource, listOpenAsks, onResourcesReset } from "@/lib/client"
import type { Ask } from "@/lib/domain/decisions"

const POLL_MS = 10_000
const NO_ASKS: readonly Ask[] = []
const answeredIds = new Set<string>()
onResourcesReset(() => answeredIds.clear())

const isUnanswered = (ask: Ask) => !answeredIds.has(ask.id)

const openAsksResource = createResource<readonly Ask[]>(
  async () => (await listOpenAsks()).filter(isUnanswered),
  { same: (current, next) => JSON.stringify(current) === JSON.stringify(next) },
)

const readOpenAsks = () => openAsksResource.load().then(() => {}, () => {})

function markAnswered(askId: string): void {
  answeredIds.add(askId)
  openAsksResource.set((openAsksResource.get() ?? NO_ASKS).filter(isUnanswered))
  void readOpenAsks()
}

/** The visible readers in the order they showed; the first one polls. */
const visibleReaders = new Set<symbol>()
const pollerListeners = new Set<() => void>()

function subscribePoller(listener: () => void): () => void {
  pollerListeners.add(listener)
  return () => { pollerListeners.delete(listener) }
}

/** Whether this reader is the one of the visible readers that polls. */
function useIsPoller(isVisible: boolean): boolean {
  const [reader] = useState(() => Symbol("open-asks-reader"))
  useEffect(() => {
    if (!isVisible) return
    // The first reader's polling starts with a read of its own
    if (visibleReaders.size > 0) void readOpenAsks()
    visibleReaders.add(reader)
    pollerListeners.forEach((listener) => listener())
    return () => {
      visibleReaders.delete(reader)
      pollerListeners.forEach((listener) => listener())
    }
  }, [isVisible, reader])
  return useSyncExternalStore(subscribePoller, () => visibleReaders.values().next().value === reader, () => false)
}

/** The open asks, oldest first; call `markAnswered` once an answer was stored. */
export function useOpenAsks({ isShown = true }: { isShown?: boolean } = {}): {
  asks: readonly Ask[]
  markAnswered: (askId: string) => void
} {
  const asks = useSyncExternalStore(openAsksResource.subscribe, openAsksResource.get, () => undefined)
  const isPageVisible = usePageVisible()
  const isTabActive = useTabActive()
  const isPoller = useIsPoller(isPageVisible && isTabActive && isShown)
  usePolling(readOpenAsks, { intervalMs: POLL_MS, active: isPoller, refreshOnFocus: true })
  return { asks: asks ?? NO_ASKS, markAnswered }
}
