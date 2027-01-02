// Time-limits the app's startup reads and reports their failures in one banner, whose retry leaves the workspace mounted.
"use client"

import { createContext, useCallback, useContext, useEffect, useEffectEvent, useId, useState, type ReactNode } from "react"
import { loadWithRetries, syncCursorReady } from "@/lib/client"
import { errorMessage } from "@/lib/utils"

type ReadFailure = { label: string; error: string; loading: boolean; retry: () => void }
type ReportFailure = (id: string, failure: ReadFailure | null) => void
const StartupReadContext = createContext<ReportFailure>(() => {})

export function StartupReadProvider({ children }: { children: ReactNode }) {
  const [failures, setFailures] = useState<Record<string, ReadFailure>>({})
  const report = useCallback<ReportFailure>((id, failure) => {
    setFailures((current) => {
      if (!failure && !(id in current)) return current
      const next = { ...current }
      if (failure) next[id] = failure
      else delete next[id]
      return next
    })
  }, [])
  const entries = Object.values(failures)
  const labels = [...new Set(entries.map((entry) => entry.label))].join(", ")
  const retrying = entries.some((entry) => entry.loading)

  return <StartupReadContext.Provider value={report}>
    {children}
    {entries.length > 0 && <section aria-label="Startup connection problems" className="fixed inset-x-4 top-14 z-[100] mx-auto flex max-w-2xl items-start gap-3 rounded-lg border border-divider bg-surface px-4 py-3 text-xs text-ink shadow-[var(--shadow-lg)]">
      <div role="status" className="min-w-0 flex-1 space-y-1">
        <p>{retrying ? "Retrying failed startup reads…" : "Some startup data could not be loaded."}</p>
        <p className="text-ink-muted">{labels}</p>
        {!retrying && <p className="text-ink-subtle">{[...new Set(entries.map((entry) => entry.error))].join(" ")}</p>}
      </div>
      <button type="button" disabled={retrying} onClick={() => entries.forEach((entry) => { if (!entry.loading) entry.retry() })}
        className="shrink-0 rounded px-2 py-1 text-ink-muted hover:bg-hover hover:text-ink disabled:opacity-50">
        {retrying ? "Retrying…" : "Retry"}
      </button>
    </section>}
  </StartupReadContext.Provider>
}

/**
 * Runs a startup read, once more by itself after a first failure, and answers why it failed.
 * A new `load` starts it again, so keep it stable.
 */
export function useStartupRead<T>(label: string, load: (signal: AbortSignal) => Promise<T>, apply: (value: T) => void, enabled = true): string | null {
  const id = useId()
  const report = useContext(StartupReadContext)
  const [error, setError] = useState<string | null>(null)
  const applyValue = useEffectEvent(apply)

  useEffect(() => {
    if (!enabled) return
    const controller = new AbortController()
    const { signal } = controller
    // Reading after the change feed holds its head means every later change arrives as an event, none is replayed.
    const loadAfterCursor = (attemptSignal: AbortSignal) => syncCursorReady().then(() => load(attemptSignal))

    const run = async (automaticRetryCount: number) => {
      setError(null)
      try {
        const value = await loadWithRetries(loadAfterCursor, signal, (_, failureCount) => failureCount <= automaticRetryCount)
        if (signal.aborted) return
        applyValue(value)
        report(id, null)
      } catch (cause) {
        if (signal.aborted) return
        const error = errorMessage(cause, "The backend request failed.")
        setError(error)
        report(id, { label, error, loading: false, retry })
      }
    }
    const retry = () => {
      report(id, { label, error: "", loading: true, retry })
      void run(0)
    }

    void run(1)
    return () => {
      controller.abort()
      report(id, null)
    }
  }, [enabled, id, label, load, report])

  return error
}
