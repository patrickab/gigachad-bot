// The plan graph of the factory panel: the drawing surface and the details strip of the selected card, beside it or below it.
// - Holds only the selection; what is open and the camera belong to the surface, the links and their changes to the strip
// - A strip stays mounted, hidden, from the start of its plan's change until the factory accepts it: its lock then blocks a second
//   change however often the selection moves, and a refusal is still there when the owner comes back to the card
// - Loaded only through ./LazyPlanGraph.ts; fills its parent's box
"use client"

import { useCallback, useLayoutEffect, useMemo, useRef, useState, type ReactElement } from "react"
import { useNowMs } from "@/hooks/useNowMs"
import type { BrainstormGraphNode } from "@/lib/domain/brainstorm"
import type { WorkGraph, WorkNode } from "agent-factory/answers"
import { cn } from "@/lib/utils"
import { PlanGraphDetails, type PlanChanges } from "./PlanGraphDetails"
import { PlanGraphSurface } from "./PlanGraphSurface"
import { figuresOf, nodeFacts } from "./planGraphModel"

const CLOCK_TICK_MS = 30_000

interface PlanGraphProps {
  work: WorkGraph
  /** The brainstorm graph's nodes of the same answer: agents, times and costs. */
  graphNodes: readonly BrainstormGraphNode[]
  /** Must stay the same object while its content does: a new one lays the graph out again. */
  shownPlanIds: ReadonlySet<string>
  /** Settles after the re-read; rejects with the factory's refusal. */
  changePlan: (planId: string, changes: PlanChanges) => Promise<void>
  /** What opens a node's existing details; null when it has none to open. */
  detailsOpenerOf: (node: WorkNode) => (() => void) | null
}

/** The plans of `shownPlanIds` with their waves and tasks. */
export function PlanGraph({ work, graphNodes, shownPlanIds, changePlan, detailsOpenerOf }: PlanGraphProps): ReactElement {
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [unsettledPlanIds, setUnsettledPlanIds] = useState<ReadonlySet<string>>(new Set())
  const factsById = useMemo(() => nodeFacts(work, graphNodes), [work, graphNodes])
  const nowMs = useNowMs(CLOCK_TICK_MS, work.nodes.some(({ state }) => state === "running"))
  const boxRef = useRef<HTMLDivElement>(null)
  /** Set when a link in the strip was followed: the strip it was in goes, so the focus has to move to the new one. */
  const isStripAwaitingFocus = useRef(false)

  useLayoutEffect(() => {
    if (!isStripAwaitingFocus.current) return
    isStripAwaitingFocus.current = false
    boxRef.current?.querySelector<HTMLElement>("[data-shown-strip] > section")?.focus()
  }, [selectedId])

  const followLink = useCallback((id: string) => {
    isStripAwaitingFocus.current = true
    setSelectedId(id)
  }, [])
  const closeStrip = () => {
    boxRef.current?.querySelector<HTMLElement>("[data-plan-graph-card] [aria-pressed=true]")?.focus()
    setSelectedId(null)
  }
  const changeWithHeldStrip = async (planId: string, changes: PlanChanges) => {
    setUnsettledPlanIds((ids) => new Set(ids).add(planId))
    await changePlan(planId, changes)
    setUnsettledPlanIds((ids) => new Set([...ids].filter((id) => id !== planId)))
  }

  const stripNodes = work.nodes.filter(({ id }) => id === selectedId || unsettledPlanIds.has(id))
  return (
    <div ref={boxRef} className="@container h-full w-full min-w-0">
      <div className="flex h-full min-w-0 flex-col @2xl:flex-row">
        <div className="relative min-h-0 min-w-0 flex-1">
          <PlanGraphSurface work={work} shownPlanIds={shownPlanIds} factsById={factsById} nowMs={nowMs} selectedId={selectedId} onSelect={setSelectedId} />
          {shownPlanIds.size === 0 && (
            <p className="absolute left-2 top-2 text-xs text-ink-faint">No plans here yet.</p>
          )}
        </div>
        {stripNodes.map((node) => {
          const isShown = node.id === selectedId
          return (
            <div key={node.id} data-shown-strip={isShown || undefined} className={cn(
              "max-h-[45%] min-w-0 shrink-0 border-t border-divider @2xl:max-h-full @2xl:w-80 @2xl:border-l @2xl:border-t-0",
              isShown ? "flex flex-col" : "hidden",
            )}>
              <PlanGraphDetails work={work} node={node} figures={figuresOf(factsById.get(node.id), nowMs)} onSelect={followLink} onClose={closeStrip}
                changePlan={changeWithHeldStrip} openDetails={detailsOpenerOf(node)} />
            </div>
          )
        })}
      </div>
    </div>
  )
}
