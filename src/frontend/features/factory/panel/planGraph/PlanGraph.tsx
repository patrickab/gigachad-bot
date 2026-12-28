// The plan graph of the factory overview: plans with their waves and tasks, whose cards open as pages.
"use client"

import { useCallback, useLayoutEffect, useRef, type ReactElement } from "react"
import { useNowMs } from "@/hooks/useNowMs"
import type { WorkGraph, WorkNode } from "agent-factory/answers"
import type { UnloadedPlans } from "../UnloadedPlan"
import { PlanGraphSurface } from "./PlanGraphSurface"
import type { NodeFacts } from "./planGraphModel"

const CLOCK_TICK_MS = 30_000

interface PlanGraphProps {
  work: WorkGraph
  /** `nodeFacts` of `work`. */
  factsById: ReadonlyMap<string, NodeFacts>
  /** Must stay the same object while its content does: a new one lays the graph out again. */
  shownPlanIds: ReadonlySet<string>
  selectedId: string | null
  onOpen: (node: WorkNode) => void
  /** A press beside the cards. */
  onClear?: () => void
  /** null when `work` holds all ended plans. */
  unloadedPlans?: UnloadedPlans | null
  /** The plan the graph is about, which starts with its waves in sight; null for a graph of many. */
  focusPlanId?: string | null
}

/** Fills its parent's box. */
export function PlanGraph({
  work, factsById, shownPlanIds, selectedId, onOpen, onClear, unloadedPlans = null, focusPlanId,
}: PlanGraphProps): ReactElement {
  const nowMs = useNowMs(CLOCK_TICK_MS, work.nodes.some(({ state }) => state === "running"))
  // A ref, so that `open` stays the same function: a new one renders every card
  const latest = useRef({ nodes: work.nodes, onOpen, onClear })
  useLayoutEffect(() => {
    latest.current = { nodes: work.nodes, onOpen, onClear }
  }, [work.nodes, onOpen, onClear])
  const open = useCallback((id: string | null) => {
    if (id === null) return latest.current.onClear?.()
    const node = latest.current.nodes.find((candidate) => candidate.id === id)
    if (node) latest.current.onOpen(node)
  }, [])
  return (
    <div className="relative h-full">
      <PlanGraphSurface work={work} shownPlanIds={shownPlanIds} factsById={factsById} nowMs={nowMs} selectedId={selectedId} onSelect={open}
        unloadedPlans={unloadedPlans} focusPlanId={focusPlanId} />
      {shownPlanIds.size === 0 && (
        <p className="absolute left-4 top-3 text-xs text-ink-subtle">
          No plans here yet.
        </p>
      )}
    </div>
  )
}
