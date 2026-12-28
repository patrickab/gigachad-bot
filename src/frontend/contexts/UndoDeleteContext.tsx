// The app's one undoable removal: a deletion or dismissal waits before it runs, with a notice to undo it.
// It runs even when the view that scheduled it is gone.
"use client"

import { createContext, useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react"
import { useRequiredContext } from "@/hooks/useRequiredContext"
import { errorMessage } from "@/lib/utils"

const UNDO_MS = 6000

/** What the notice calls the removal, each followed by its label. */
interface RemovalWording { done: string; running: string; failed: string }
const DELETION_WORDING: RemovalWording = { done: "Deleted", running: "Deleting", failed: "Could not delete" }
export const DISMISSAL_WORDING: RemovalWording = { done: "Dismissed", running: "Dismissing", failed: "Could not dismiss" }

type PendingDelete = { keys: readonly string[], label: string, run: () => Promise<void>, onUndo?: () => void, wording: RemovalWording }
type UndoDeleteContextValue = {
  /**
   * Runs `run` once the time to undo has passed, at once when another removal is scheduled or the page is hidden or left.
   *
   * - The caller hides the row while `pending(key)`, or removes it right away and puts it back in `onUndo`
   * - `onUndo` also runs when `run` rejects, and the notice shows why
   */
  schedule: (key: string | readonly string[], label: string, run: () => Promise<void>, onUndo?: () => void, wording?: RemovalWording) => void
  /** Whether `key` can still be undone or its `run` has not settled. */
  pending: (key: string) => boolean
}

const UndoDeleteContext = createContext<UndoDeleteContextValue | null>(null)

export function UndoDeleteProvider({ children }: { children: ReactNode }) {
  const [item, setItem] = useState<PendingDelete | null>(null)
  const [committing, setCommitting] = useState<ReadonlySet<PendingDelete>>(() => new Set())
  const [error, setError] = useState("")
  const undoableRef = useRef<PendingDelete | null>(null)
  const timer = useRef<number | undefined>(undefined)

  const commit = useCallback((candidate: PendingDelete) => {
    if (undoableRef.current !== candidate) return
    undoableRef.current = null
    window.clearTimeout(timer.current)
    setCommitting((candidates) => new Set(candidates).add(candidate))
    void Promise.resolve().then(candidate.run).then(() => {
      setItem((active) => active === candidate ? null : active)
    }).catch((cause: unknown) => {
      candidate.onUndo?.()
      setItem((active) => active === candidate ? null : active)
      setError(errorMessage(cause, `${candidate.wording.failed} ${candidate.label}`))
    }).finally(() => setCommitting((candidates) => {
      const remaining = new Set(candidates)
      remaining.delete(candidate)
      return remaining
    }))
  }, [])

  const schedule = useCallback<UndoDeleteContextValue["schedule"]>((key, label, run, onUndo, wording = DELETION_WORDING) => {
    if (undoableRef.current) commit(undoableRef.current)
    const candidate = { keys: typeof key === "string" ? [key] : key, label, run, onUndo, wording }
    undoableRef.current = candidate
    setItem(candidate)
    setError("")
    timer.current = window.setTimeout(() => commit(candidate), UNDO_MS)
  }, [commit])

  useEffect(() => () => window.clearTimeout(timer.current), [])

  // A reload or close would drop the removal with its timer
  useEffect(() => {
    const commitPending = () => { if (undoableRef.current) commit(undoableRef.current) }
    const onVisibility = () => { if (document.visibilityState === "hidden") commitPending() }
    window.addEventListener("pagehide", commitPending)
    document.addEventListener("visibilitychange", onVisibility)
    return () => {
      window.removeEventListener("pagehide", commitPending)
      document.removeEventListener("visibilitychange", onVisibility)
    }
  }, [commit])

  const undo = () => {
    undoableRef.current?.onUndo?.()
    undoableRef.current = null
    window.clearTimeout(timer.current)
    setItem(null)
  }

  const pendingKeys = useMemo(() => new Set([...(item ? [item] : []), ...committing].flatMap(({ keys }) => keys)), [item, committing])
  const pending = useCallback((key: string) => pendingKeys.has(key), [pendingKeys])
  const value = useMemo(() => ({ schedule, pending }), [schedule, pending])
  const itemCommitting = item !== null && committing.has(item)

  return (
    <UndoDeleteContext.Provider value={value}>
      {children}
      {(item || error) && <div role="status" className="fixed bottom-5 left-1/2 z-[100] flex max-w-[90vw] -translate-x-1/2 items-center gap-3 rounded-lg border border-divider bg-surface-elevated px-3 py-2 text-sm text-ink shadow-lg">
        <span>{error || (itemCommitting ? `${item.wording.running} ${item.label}…` : `${item?.wording.done} ${item?.label}`)}</span>
        {item && !itemCommitting ? <button type="button" onClick={undo} className="font-medium text-ink hover:underline">Undo</button>
          : error ? <button type="button" onClick={() => setError("")} aria-label="Close error" className="text-ink-muted hover:text-ink">×</button> : null}
      </div>}
    </UndoDeleteContext.Provider>
  )
}

export function useUndoDelete(): UndoDeleteContextValue {
  return useRequiredContext(UndoDeleteContext, "useUndoDelete needs UndoDeleteProvider")
}
