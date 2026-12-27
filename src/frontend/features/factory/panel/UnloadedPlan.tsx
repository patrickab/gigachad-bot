// What a view shows of an ended plan it opens before the plan's waves, agents, points and feedback are loaded (contract plans-view-slim).
// - Showing it is what loads the plan: whatever opens an ended plan mounts `UnloadedPlan`, or names it to `usePlanLoads`
// - A failure is shown where the plan was opened, nothing else reports it; closing and opening the plan tries again too
// Consumes `loadPlan` of ./useBrainstorm, where a call joins a running load. Used by the list, the document and ./planGraph.
"use client"

import { useCallback, useEffect, useState } from "react"
import { ErrorText } from "@/components/ui/ErrorText"
import { cn, describeError } from "@/lib/utils"
import type { BrainstormSettledPlan } from "agent-factory/answers"
import type { BrainstormData } from "./useBrainstorm"

type LoadPlan = BrainstormData["loadPlan"]

/** The ended plans that are not loaded, by id, and what loads one. */
export interface UnloadedPlans {
  settledById: Readonly<Record<string, BrainstormSettledPlan>>
  loadPlan: LoadPlan
}

const NO_FAILURES: ReadonlyMap<string, string> = new Map()

/** Loads the ended plans `planIds`; `failures` tells by plan id why a load failed, until `retry` or another set of ids. */
export function usePlanLoads(planIds: readonly string[], loadPlan: LoadPlan) {
  const [failures, setFailures] = useState(NO_FAILURES)
  const load = useCallback(async (planId: string) => {
    try {
      await loadPlan(planId)
    } catch (failure) {
      setFailures((known) => new Map(known).set(planId, describeError(failure)))
    }
  }, [loadPlan])

  const planIdsAsText = JSON.stringify(planIds)
  useEffect(() => {
    for (const planId of JSON.parse(planIdsAsText) as string[]) void load(planId)
    return () => setFailures(NO_FAILURES)
  }, [planIdsAsText, load])

  const retry = useCallback((planId: string) => {
    setFailures((known) => new Map([...known].filter(([id]) => id !== planId)))
    void load(planId)
  }, [load])
  return { failures, retry }
}

/** Loads the ended plan `planId` and stands for what hangs under it until that is there. */
export function UnloadedPlan({ planId, loadPlan, className }: { planId: string; loadPlan: LoadPlan; className?: string }) {
  const { failures, retry } = usePlanLoads([planId], loadPlan)
  const failure = failures.get(planId)
  if (failure === undefined) return <p role="status" className={cn("text-[11px] text-ink-faint", className)}>Loading the plan…</p>
  return (
    <div className={cn("flex min-w-0 items-baseline gap-1", className)}>
      <ErrorText className="min-w-0 break-words text-[11px]">The plan could not be loaded: {failure}</ErrorText>
      <button type="button" onClick={() => retry(planId)}
        className="shrink-0 rounded px-1 text-[11px] text-ink-muted hover:bg-hover hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted">
        Retry
      </button>
    </div>
  )
}
