// The plan graph of the factory panel: the drawing surface with the details of the selected card in the shared details panel.
// - Holds the selection and where each plan's changes stand; what is open and the camera belong to the surface, which also
//   brings a newly selected card into view
// - Changes are kept per plan, not in the details: a plan's lock blocks a second change however often the selection moves, and
//   a refusal or a new link typed so far is still there when the owner comes back to the card
// - Loaded only through ./LazyPlanGraph.ts; fills its parent's box
"use client"

import { useEffect, useMemo, useRef, useState, type ReactElement, type ReactNode, type RefObject } from "react"
import { DiagramDetails } from "@/components/diagram/DiagramDetails"
import { useNowMs } from "@/hooks/useNowMs"
import type { BrainstormGraphNode } from "@/lib/domain/brainstorm"
import { describeError } from "@/lib/utils"
import type { WorkGraph, WorkNode } from "agent-factory/answers"
import type { DecisionItem } from "../decideInbox"
import { KIND_LABELS, PlanActions, PlanGraphDetails, type PlanChanges, type PlanChangeState } from "./PlanGraphDetails"
import { PlanGraphSurface } from "./PlanGraphSurface"
import { nodeFacts } from "./planGraphModel"

const CLOCK_TICK_MS = 30_000

interface PlanGraphProps {
  work: WorkGraph
  /** The brainstorm graph's nodes of the same answer: agents, times and costs. */
  graphNodes: readonly BrainstormGraphNode[]
  /** Must stay the same object while its content does: a new one lays the graph out again. */
  shownPlanIds: ReadonlySet<string>
  /** The owner's open decisions by the node they belong to. Must stay the same object while its content does: a new one computes all facts again. */
  decisionsByNodeId: ReadonlyMap<string, readonly DecisionItem[]>
  /** The rows that answer the given decisions, those of the Decide inbox. */
  renderDecisions: (items: readonly DecisionItem[]) => ReactNode
  /** Settles after the re-read; rejects with the factory's refusal. */
  changePlan: (planId: string, changes: PlanChanges) => Promise<void>
  /** What opens a node's existing details; null when it has none to open. */
  detailsOpenerOf: (node: WorkNode) => (() => void) | null
}

/** The plans of `shownPlanIds` with their waves and tasks. */
export function PlanGraph({
  work, graphNodes, shownPlanIds, decisionsByNodeId, renderDecisions, changePlan, detailsOpenerOf,
}: PlanGraphProps): ReactElement {
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const detailsRef = useRef<HTMLDivElement>(null)
  const lastSelectedId = useRef<string | null>(null)
  useEffect(() => {
    if (selectedId !== null) lastSelectedId.current = selectedId
  }, [selectedId])
  const { changeStateOf, change, updateChangeState } = usePlanChanges(changePlan, detailsRef)
  const factsById = useMemo(() => nodeFacts(work, graphNodes, decisionsByNodeId), [work, graphNodes, decisionsByNodeId])
  const nowMs = useNowMs(CLOCK_TICK_MS, work.nodes.some(({ state }) => state === "running"))

  const node = work.nodes.find(({ id }) => id === selectedId)
  const changeState = changeStateOf(selectedId)
  const details = node && (
    <PlanGraphDetails key={node.id} ref={detailsRef} work={work} node={node} factsById={factsById} nowMs={nowMs}
      onSelect={setSelectedId} renderDecisions={renderDecisions} changeState={changeState}
      change={(changes) => change(node.id, changes)} onNewLinkChange={(newLink) => updateChangeState(node.id, { newLink })} />
  )
  const actions = node && (
    <PlanActions node={node} isChanging={changeState.isChanging} onChange={(changes) => void change(node.id, changes)}
      openDetails={detailsOpenerOf(node)} />
  )

  return (
    <DiagramDetails label="Details" title={node && KIND_LABELS[node.kind]} actions={actions} details={details ?? null}
      onClose={() => setSelectedId(null)} focusAfterClose={(diagram) => selectButtonOf(lastSelectedId.current, diagram)}>
      <PlanGraphSurface work={work} shownPlanIds={shownPlanIds} factsById={factsById} nowMs={nowMs} selectedId={selectedId} onSelect={setSelectedId} />
      {shownPlanIds.size === 0 && (
        <p className="absolute left-4 top-3 text-xs text-ink-subtle">
          {work.nodes.length === 0 ? "No plans here yet." : "This session has no plans. Global shows those of all sessions."}
        </p>
      )}
    </DiagramDetails>
  )
}

/** After following links the card pressed first can lie far away: focusing it would move the camera off the one just read. */
function selectButtonOf(cardId: string | null, diagram: HTMLElement): HTMLElement | null {
  const card = [...diagram.querySelectorAll<HTMLElement>("[data-plan-graph-card]")].find(({ dataset }) => dataset.planGraphCard === cardId)
  return card?.querySelector<HTMLElement>("button[aria-pressed]") ?? null
}

const UNCHANGED: PlanChangeState = { isChanging: false, refusal: null, newLink: null }

/** Runs one change per plan at a time and keeps where each plan's changes stand. */
function usePlanChanges(changePlan: PlanGraphProps["changePlan"], detailsRef: RefObject<HTMLElement | null>) {
  const [changeStates, setChangeStates] = useState<ReadonlyMap<string, PlanChangeState>>(new Map())
  const changeStateOf = (planId: string | null) => changeStates.get(planId ?? "") ?? UNCHANGED
  const updateChangeState = (planId: string, fields: Partial<PlanChangeState>) =>
    setChangeStates((states) => new Map(states).set(planId, { ...(states.get(planId) ?? UNCHANGED), ...fields }))

  /** True once the factory accepted the change, false with its refusal kept. */
  const change = async (planId: string, changes: PlanChanges): Promise<boolean> => {
    if (changeStateOf(planId).isChanging) return false
    // The pressed button is disabled now and would drop the focus, and Escape with it, out of the panel
    if (document.activeElement instanceof HTMLButtonElement) detailsRef.current?.focus({ preventScroll: true })
    updateChangeState(planId, { isChanging: true, refusal: null })
    try {
      await changePlan(planId, changes)
      updateChangeState(planId, { isChanging: false })
      return true
    } catch (failure) {
      updateChangeState(planId, { isChanging: false, refusal: describeError(failure) })
      return false
    }
  }
  return { changeStateOf, change, updateChangeState }
}
