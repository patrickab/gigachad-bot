// What the factory's tree, graph and pages read of a repository's brainstorm, and whose plans the tree and the graph show.
"use client"

import { useEffect, useMemo } from "react"
import { useUnchangedValue } from "@/components/diagram/useUnchangedItems"
import type { WorkGraph } from "agent-factory/answers"
import { useStore } from "@/hooks/useStore"
import type { BrainstormGraphNode, BrainstormRef } from "@/lib/domain/brainstorm"
import { createStore } from "@/lib/store"
import { brainstormOverview } from "./brainstormOverview"
import { decisionItems } from "./decideInbox"
import { useDecisionsByNodeId } from "./decisionsByNodeId"
import { nodeFacts } from "./planGraph/planGraphModel"
import type { UnloadedPlans } from "./UnloadedPlan"
import { useBrainstorm } from "./useBrainstorm"

/** The options of whose plans show. */
export const PLAN_SCOPES = [["local", "Local"], ["global", "Global"]] as const
export type PlanScope = (typeof PLAN_SCOPES)[number][0]

/** What the factory view was opened for: its plans show in full at first, a session's own ones alone. */
export type FactoryViewOf = "project" | "session"

const planScopes = createStore<Readonly<Record<FactoryViewOf, PlanScope>>>({ project: "global", session: "local" })
export const switchPlanScope = (viewOf: FactoryViewOf, scope: PlanScope) => planScopes.set({ ...planScopes.get(), [viewOf]: scope })

export const usePlanScope = (viewOf: FactoryViewOf): PlanScope => useStore(planScopes, (scopes) => scopes[viewOf])

/** Ends what was switched to with each look at a session's view, so that it always opens on that session's own plans. */
export function useOwnPlansFirst(viewOf: FactoryViewOf, isShown: boolean) {
  useEffect(() => {
    if (viewOf === "session" && isShown) return () => switchPlanScope("session", "local")
  }, [viewOf, isShown])
}

/** Until the brainstorm is read. */
const NO_WORK: WorkGraph = { nodes: [] }
const NO_GRAPH_NODES: BrainstormGraphNode[] = []

export type PlanPages = ReturnType<typeof usePlanPages>

export function usePlanPages(brainstormRef: BrainstormRef | null, origin: string | null, isShown: boolean) {
  const brainstorm = useBrainstorm(brainstormRef, origin, isShown)
  const { brainstorm: answer, loadPlan } = brainstorm
  const sections = useMemo(() => (answer === null ? [] : brainstormOverview(answer)), [answer])
  const cards = useMemo(() => sections.flatMap((section) => section.cards), [sections])
  const decisions = useMemo(() => decisionItems(cards), [cards])
  // The plan graph lays out anew for each new object it is given
  const work = useUnchangedValue(answer?.work ?? NO_WORK)
  const graphNodes = useUnchangedValue(answer?.graph.nodes ?? NO_GRAPH_NODES)
  const settledPlans = useUnchangedValue(answer?.settledPlans)
  const decisionsByNodeId = useDecisionsByNodeId(decisions, cards, work)
  const factsById = useMemo(
    () => nodeFacts(work, graphNodes, decisionsByNodeId, settledPlans),
    [work, graphNodes, decisionsByNodeId, settledPlans],
  )
  const unloadedPlans = useMemo<UnloadedPlans | null>(
    () => (settledPlans === undefined ? null : { settledById: settledPlans, loadPlan }), [settledPlans, loadPlan],
  )
  return { brainstorm, answer, work, sections, cards, factsById, unloadedPlans }
}
