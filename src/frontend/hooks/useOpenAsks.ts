// The open decision asks (contract decision-asks-api), one shared read for every view of them: the factory panel's inbox and
// the phone's list. A view is visible while the page, its app tab and `isShown` are.
// - Read when a view becomes visible and, while one is, on the thread socket's `asks_changed` and on each open of that socket
//   (contract decision-push): never on a timer. A hidden view holds no socket and causes no read
// - A failed read keeps the asks shown
// - An answered ask is filtered from every later answer, so a read begun before the answer cannot bring it back
"use client"

import { useEffect, useSyncExternalStore } from "react"
import { useTabActive } from "@/contexts/TabContext"
import { usePageVisible } from "@/hooks/usePolling"
import { createResource, KEEP_EQUAL, listOpenAsks, observeThreadSocket, onResourcesReset } from "@/lib/client"
import type { Ask } from "@/lib/domain/decisions"

const NO_ASKS: readonly Ask[] = []
const answeredIds = new Set<string>()
onResourcesReset(() => answeredIds.clear())

const isUnanswered = (ask: Ask) => !answeredIds.has(ask.id)

const openAsksResource = createResource<readonly Ask[]>(
  async () => (await listOpenAsks()).filter(isUnanswered),
  KEEP_EQUAL,
)

/** Read the asks as they are from now on; the calls of all views for one change share one request. */
function readOpenAsks(): void {
  openAsksResource.invalidate()
  openAsksResource.load().catch(() => {})
}

function markAnswered(askId: string): void {
  answeredIds.add(askId)
  openAsksResource.set((openAsksResource.get() ?? NO_ASKS).filter(isUnanswered))
}

/** The open asks, oldest first; call `markAnswered` once an answer was stored. */
export function useOpenAsks({ isShown = true }: { isShown?: boolean } = {}): {
  asks: readonly Ask[]
  markAnswered: (askId: string) => void
} {
  const asks = useSyncExternalStore(openAsksResource.subscribe, openAsksResource.get, () => undefined)
  const isPageVisible = usePageVisible()
  const isTabActive = useTabActive()
  const isVisible = isPageVisible && isTabActive && isShown
  useEffect(() => {
    if (!isVisible) return
    readOpenAsks()
    return observeThreadSocket({ onAsksChanged: readOpenAsks, onOpen: readOpenAsks }, { hold: true })
  }, [isVisible])
  return { asks: asks ?? NO_ASKS, markAnswered }
}
