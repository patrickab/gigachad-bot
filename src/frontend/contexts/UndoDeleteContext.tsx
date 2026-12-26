// The app's one undoable removal: a deletion, or a dismissal through `DISMISSAL_WORDING`, waits six seconds before it runs, with a notice to undo it.
// - Pending removals live here, not in the view that scheduled them: they run, and hide their rows, also after that view is gone
// - Leaving or hiding the page runs a waiting one at once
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
   * Starts a deletion the user can undo for six seconds; `run` commits it when that window closes.
   * Only one deletion is undoable at a time: scheduling another commits the current one at once.
   * A caller either hides the row while `pending(key)` holds, or removes it optimistically and
   * passes `onUndo` to put it back. `onUndo` runs on Undo and when `run` rejects; a rejection's
   * message is shown in the notice. Several keys are removed and undone together.
   */
  schedule: (key: string | readonly string[], label: string, run: () => Promise<void>, onUndo?: () => void, wording?: RemovalWording) => void
  /** Whether `key` is undoable or its commit is still in flight; hidden rows stay hidden until it settles. */
  pending: (key: string) => boolean
}

const UndoDeleteContext = createContext<UndoDeleteContextValue | null>(null)

/** Owns the single undoable deletion and renders its notice (Undo, progress, or the refusal). */
export function UndoDeleteProvider({ children }: { children: ReactNode }) {
  const [item, setItem] = useState<PendingDelete | null>(null)
  const [committing, setCommitting] = useState<ReadonlySet<PendingDelete>>(() => new Set())
  const [error, setError] = useState("")
  // The undoable deletion, read synchronously by `schedule` and `undo`; `item` is what the notice shows.
  const current = useRef<PendingDelete | null>(null)
  const timer = useRef<number | undefined>(undefined)

  const commit = useCallback((candidate: PendingDelete) => {
    if (current.current !== candidate) return
    current.current = null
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
    if (current.current) commit(current.current)
    const candidate = { keys: typeof key === "string" ? [key] : key, label, run, onUndo, wording }
    current.current = candidate
    setItem(candidate)
    setError("")
    timer.current = window.setTimeout(() => commit(candidate), UNDO_MS)
  }, [commit])

  useEffect(() => () => window.clearTimeout(timer.current), [])

  // Leaving the page (reload, close, another browser tab) commits the pending deletion instead of dropping it with the timer.
  useEffect(() => {
    const commitPending = () => { if (current.current) commit(current.current) }
    const onVisibility = () => { if (document.visibilityState === "hidden") commitPending() }
    window.addEventListener("pagehide", commitPending)
    document.addEventListener("visibilitychange", onVisibility)
    return () => {
      window.removeEventListener("pagehide", commitPending)
      document.removeEventListener("visibilitychange", onVisibility)
    }
  }, [commit])

  const undo = () => {
    current.current?.onUndo?.()
    current.current = null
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

/** The app's undoable-deletion API; must be rendered under `UndoDeleteProvider`. */
export function useUndoDelete(): UndoDeleteContextValue {
  return useRequiredContext(UndoDeleteContext, "useUndoDelete needs UndoDeleteProvider")
}
