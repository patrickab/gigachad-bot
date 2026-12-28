// What the pages of the factory (./FactoryItemPage, ./FactoryGraphPage) read of a repository's brainstorm: its cards, the plan graph's inputs and the open decisions.
"use client"

import { useMemo } from "react"
import { useUnchangedValue } from "@/components/diagram/useUnchangedItems"
import { useOpenAsks } from "@/hooks/useOpenAsks"
import type { WorkGraph } from "agent-factory/answers"
import type { Brainstorm, BrainstormGraphNode, BrainstormRef } from "@/lib/domain/brainstorm"
import { brainstormOverview } from "./brainstormOverview"
import { decisionItems } from "./decideInbox"
import { useDecisionsByNodeId } from "./decisionsByNodeId"
import { nodeFacts } from "./planGraph/planGraphModel"
import type { UnloadedPlans } from "./UnloadedPlan"
import { useBrainstorm } from "./useBrainstorm"

/** The options of whose plans show. */
export const PLAN_SCOPES = [["local", "Local"], ["global", "Global"]] as const

/** Until the brainstorm is read. */
const NO_WORK: WorkGraph = { nodes: [] }
const NO_GRAPH_NODES: BrainstormGraphNode[] = []

export function usePlanPages(brainstormRef: BrainstormRef, origin: string | null, isShown: boolean) {
  const brainstorm = useBrainstorm(brainstormRef, origin, isShown)
  const { asks, markAnswered } = useOpenAsks({ isShown })
  const { brainstorm: answer, loadPlan } = brainstorm
  const sections = useMemo(() => (answer === null ? [] : brainstormOverview(answer)), [answer])
  const cards = useMemo(() => sections.flatMap((section) => section.cards), [sections])
  const decisions = useMemo(() => decisionItems(cards, asks), [cards, asks])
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
  return { brainstorm, answer, work, sections, cards, factsById, markAnswered, unloadedPlans }
}

/** The agent page of a task that was started, null for every other node. */
export function coderHandle(answer: Brainstorm | null, nodeId: string): string | null {
  const node = answer?.graph.nodes.find(({ id }) => id === nodeId)
  return node?.kind === "task" && node.span ? `coder:${nodeId}` : null
}
