// The plan graph of the factory overview: plans with their waves and tasks, whose cards open as pages.
"use client"

import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, type ReactElement } from "react"
import { useNowMs } from "@/hooks/useNowMs"
import type { BrainstormGraphNode } from "@/lib/domain/brainstorm"
import type { WorkGraph, WorkNode } from "agent-factory/answers"
import type { DecisionItem } from "../decideInbox"
import type { UnloadedPlans } from "../UnloadedPlan"
import { PlanGraphSurface } from "./PlanGraphSurface"
import { nodeFacts } from "./planGraphModel"

const CLOCK_TICK_MS = 30_000

interface PlanGraphProps {
  work: WorkGraph
  /** The brainstorm graph of the same answer as `work`. */
  graphNodes: readonly BrainstormGraphNode[]
  /** Must stay the same object while its content does: a new one lays the graph out again. */
  shownPlanIds: ReadonlySet<string>
  /** Must stay the same object while its content does: a new one computes all facts again. */
  decisionsByNodeId: ReadonlyMap<string, readonly DecisionItem[]>
  selectedId: string | null
  onOpen: (node: WorkNode) => void
  /** null when `work` and `graphNodes` hold all ended plans. */
  unloadedPlans?: UnloadedPlans | null
  /** Called once the graph is mounted. Keep it stable. */
  onDrawn?: () => void
}

/** Fills its parent's box. */
export function PlanGraph({
  work, graphNodes, shownPlanIds, decisionsByNodeId, selectedId, onOpen, unloadedPlans = null, onDrawn,
}: PlanGraphProps): ReactElement {
  useEffect(() => onDrawn?.(), [onDrawn])
  const settledPlans = unloadedPlans?.settledById
  const factsById = useMemo(
    () => nodeFacts(work, graphNodes, decisionsByNodeId, settledPlans), [work, graphNodes, decisionsByNodeId, settledPlans],
  )
  const nowMs = useNowMs(CLOCK_TICK_MS, work.nodes.some(({ state }) => state === "running"))
  // A ref, so that `open` stays the same function: a new one renders every card
  const latest = useRef({ nodes: work.nodes, onOpen })
  useLayoutEffect(() => {
    latest.current = { nodes: work.nodes, onOpen }
  }, [work.nodes, onOpen])
  const open = useCallback((id: string | null) => {
    const node = latest.current.nodes.find((candidate) => candidate.id === id)
    if (node) latest.current.onOpen(node)
  }, [])
  return (
    <div className="relative h-full">
      <PlanGraphSurface work={work} shownPlanIds={shownPlanIds} factsById={factsById} nowMs={nowMs} selectedId={selectedId} onSelect={open}
        unloadedPlans={unloadedPlans} />
      {shownPlanIds.size === 0 && (
        <p className="absolute left-4 top-3 text-xs text-ink-subtle">
          {work.nodes.length === 0 ? "No plans here yet." : "This session has no plans. Global shows those of all sessions."}
        </p>
      )}
    </div>
  )
}
