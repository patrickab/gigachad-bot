// The owner's open decisions by the node of the plan graph they belong to, for the overview (./FactorySidebar) and a node's page (./FactoryItemPage).
"use client"

import { useMemo } from "react"
import type { WorkGraph } from "agent-factory/answers"
import type { OverviewCard } from "./brainstormOverview"
import { decisionsByNode, type DecisionItem } from "./decideInbox"

/** The inbox's `decisions` by their node of `work`; the same map until its content changes, as the graph computes all facts anew for another. */
export function useDecisionsByNodeId(
  decisions: readonly DecisionItem[], cards: readonly OverviewCard[], work: WorkGraph | undefined,
): ReadonlyMap<string, readonly DecisionItem[]> {
  const entriesAsText = useMemo(
    () => JSON.stringify(work === undefined ? [] : [...decisionsByNode(decisions, cards, work)]), [decisions, cards, work],
  )
  return useMemo(() => new Map(JSON.parse(entriesAsText) as [string, DecisionItem[]][]), [entriesAsText])
}
