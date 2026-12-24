// Binds a component to a shared factory read (contract factory-read-client): the one way a view reads a factory list.
// - Every reader of equal params shares one read; none runs while no reader of it is visible
// - Works with `lib/client/state/factoryReads.ts`, which keeps the answers and paces the reads
"use client"

import { useCallback, useEffect, useSyncExternalStore } from "react"
import { useTabActive } from "@/contexts/TabContext"
import { usePageVisible } from "@/hooks/usePolling"
import { factoryRead, subscribeFactoryReads, type FactoryReadAction, type FactoryReadAnswers } from "@/lib/client"
import { errorMessage } from "@/lib/utils"

interface FactoryReadOptions {
  /** Whether the view shows inside its tab, e.g. false for a folded panel; default true. */
  isShown?: boolean
  /** The least time between the end of a read a notice caused and the next one; by default, and at least, the notice stream's own rest. */
  restMs?: number
}

/**
 * The answer of the factory's `action` with `params` (null reads nothing), kept current while the reader is visible: page
 * visible, app tab in front, `isShown`.
 *
 * - A failed read keeps the last `answer` and sets `error`, the next good one clears it
 * - `refresh` settles once a read begun after the call ended, and never rejects
 */
export function useFactoryRead<A extends FactoryReadAction>(
  action: A,
  params: Record<string, unknown> | null,
  { isShown = true, restMs = 0 }: FactoryReadOptions = {},
): { answer: FactoryReadAnswers[A] | undefined; error: string | null; refresh: () => Promise<void> } {
  const read = params === null ? null : factoryRead(action, params)
  const answer = useSyncExternalStore(subscribeFactoryReads, () => read?.resource.get(), () => undefined)
  const failure = useSyncExternalStore(subscribeFactoryReads, () => read?.failure() ?? null, () => null)
  const isPageVisible = usePageVisible()
  const isTabActive = useTabActive()
  const isVisible = isPageVisible && isTabActive && isShown

  useEffect(() => read?.watch(), [read])
  useEffect(() => isVisible ? read?.show(restMs) : undefined, [read, isVisible, restMs])

  const refresh = useCallback(() => read?.refresh() ?? Promise.resolve(), [read])
  return { answer, error: failure === null ? null : errorMessage(failure, "Factory is unreachable"), refresh }
}
