// Runs the owner's changes of a brainstorm card and keeps a failed one's message with the card until dismissed or a later success.
"use client"

import { useCallback, useState } from "react"
import { describeError } from "@/lib/utils"

export interface CardRuns {
  refusalOf: (cardId: string) => string | null
  dismiss: (cardId: string) => void
  /** Resolves to whether `action` succeeded. */
  run: (cardId: string, action: () => Promise<unknown>) => Promise<boolean>
  keepOnly: (cardIds: ReadonlySet<string>) => void
}

export function useCardRuns(): CardRuns {
  const [refusals, setRefusals] = useState<Readonly<Record<string, string>>>({})
  const setRefusal = useCallback((cardId: string, refusal: string | null) => setRefusals((current) => {
    if (refusal !== null) return { ...current, [cardId]: refusal }
    if (!(cardId in current)) return current
    const remaining = { ...current }
    delete remaining[cardId]
    return remaining
  }), [])
  const run = useCallback(async (cardId: string, action: () => Promise<unknown>) => {
    try {
      await action()
      setRefusal(cardId, null)
      return true
    } catch (failure) {
      setRefusal(cardId, describeError(failure))
      return false
    }
  }, [setRefusal])
  const keepOnly = (cardIds: ReadonlySet<string>) => {
    const kept = Object.entries(refusals).filter(([cardId]) => cardIds.has(cardId))
    if (kept.length !== Object.keys(refusals).length) setRefusals(Object.fromEntries(kept))
  }
  return { refusalOf: (cardId) => refusals[cardId] ?? null, dismiss: (cardId) => setRefusal(cardId, null), run, keepOnly }
}
