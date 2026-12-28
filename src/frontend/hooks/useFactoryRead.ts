// The one way a view reads a factory list: every reader of equal params shares one read, and none runs while no reader is visible.
"use client"

import { useCallback, useEffect, useSyncExternalStore } from "react"
import { useIsInFront } from "@/contexts/TabContext"
import { usePageVisible } from "@/hooks/usePolling"
import { factoryRead, subscribeFactoryReads, type FactoryReadAction, type FactoryReadAnswers, type FactoryViewRead } from "@/lib/client"
import { errorMessage } from "@/lib/utils"

/** The factory's own word for a refusal, e.g. `not_found`. */
const codeOf = (failure: unknown): string | null =>
  failure instanceof Error && "code" in failure && typeof failure.code === "string" ? failure.code : null

interface FactoryReadOptions<Answer> {
  /** Whether the view shows inside its tab, e.g. false for a folded panel; default true. */
  isShown?: boolean
  /** Whether the held answer is to be read again on every notice, without the declared rest; default never. */
  isUrgent?: (answer: Answer) => boolean
}

/**
 * The answer of a view's declared read (null reads nothing), kept current while the page, the tab and the view show.
 *
 * - A failed read keeps the last `answer` and sets `error` and `errorCode`; the next good one clears both
 * - `refresh` settles once a read begun after the call ended, and never rejects
 */
export function useFactoryRead<A extends FactoryReadAction>(
  declared: FactoryViewRead<A> | null,
  { isShown = true, isUrgent }: FactoryReadOptions<FactoryReadAnswers[A]> = {},
): { answer: FactoryReadAnswers[A] | undefined; error: string | null; errorCode: string | null; refresh: () => Promise<void> } {
  const read = declared === null ? null : factoryRead(declared)
  const answer = useSyncExternalStore(subscribeFactoryReads, () => read?.resource.get(), () => undefined)
  const isRestSkipped = answer !== undefined && isUrgent?.(answer) === true
  const restMs = isRestSkipped ? 0 : declared?.restMs ?? 0
  const failure = useSyncExternalStore(subscribeFactoryReads, () => read?.failure() ?? null, () => null)
  const isPageVisible = usePageVisible()
  const isInFront = useIsInFront()
  const isVisible = isPageVisible && isInFront && isShown

  useEffect(() => read?.watch(), [read])
  useEffect(() => isVisible ? read?.show(restMs) : undefined, [read, isVisible, restMs])

  const refresh = useCallback(() => read?.refresh() ?? Promise.resolve(), [read])
  return { answer, error: failure === null ? null : errorMessage(failure, "Factory is unreachable"), errorCode: codeOf(failure), refresh }
}
