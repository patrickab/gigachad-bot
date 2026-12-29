// Loads an ended plan once a view opens it, and shows the loading state or the failure in its place.
"use client"

import { useCallback, useEffect, useState } from "react"
import { useUnchangedValue } from "@/components/diagram/useUnchangedItems"
import { ErrorText } from "@/components/ui/ErrorText"
import { cn, describeError } from "@/lib/utils"
import type { BrainstormSettledPlan } from "agent-factory/answers"
import type { BrainstormData } from "./useBrainstorm"

type LoadPlan = BrainstormData["loadPlan"]

export interface UnloadedPlans {
  settledById: Readonly<Record<string, BrainstormSettledPlan>>
  loadPlan: LoadPlan
}

const NO_FAILURES: ReadonlyMap<string, string> = new Map()

/** `failures` holds by plan id why a load failed, until `retry` or another set of ids. */
export function usePlanLoads(planIds: readonly string[], loadPlan: LoadPlan) {
  const [failures, setFailures] = useState(NO_FAILURES)
  const load = useCallback(async (planId: string) => {
    try {
      await loadPlan(planId)
    } catch (failure) {
      setFailures((known) => new Map(known).set(planId, describeError(failure)))
    }
  }, [loadPlan])

  const unchangedPlanIds = useUnchangedValue(planIds)
  useEffect(() => {
    for (const planId of unchangedPlanIds) void load(planId)
    return () => setFailures(NO_FAILURES)
  }, [unchangedPlanIds, load])

  const retry = useCallback((planId: string) => {
    setFailures((known) => new Map([...known].filter(([id]) => id !== planId)))
    void load(planId)
  }, [load])
  return { failures, retry }
}

export function UnloadedPlan({ planId, loadPlan, className }: { planId: string; loadPlan: LoadPlan; className?: string }) {
  const { failures, retry } = usePlanLoads([planId], loadPlan)
  const failure = failures.get(planId)
  if (failure === undefined) return <p role="status" className={cn("text-[11px] text-ink-faint", className)}>Loading the plan…</p>
  return (
    <div className={cn("flex min-w-0 items-baseline gap-1", className)}>
      <ErrorText className="min-w-0 break-words text-[11px]">The plan could not be loaded: {failure}</ErrorText>
      <button type="button" onClick={() => retry(planId)}
        className="shrink-0 rounded px-1 text-[11px] text-ink-muted hover:bg-hover hover:text-ink">
        Retry
      </button>
    </div>
  )
}
