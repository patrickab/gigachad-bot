// The owner's open decisions by the node of the plan graph they belong to.
"use client"

import { useMemo } from "react"
import type { WorkGraph } from "agent-factory/answers"
import { useUnchangedValue } from "@/components/diagram/useUnchangedItems"
import type { OverviewCard } from "./brainstormOverview"
import { decisionsByNode, type DecisionItem } from "./decideInbox"

/** `decisions` by their node of `work`; the same map until its content changes, as the graph lays out anew for another. */
export function useDecisionsByNodeId(
  decisions: readonly DecisionItem[], cards: readonly OverviewCard[], work: WorkGraph | undefined,
): ReadonlyMap<string, readonly DecisionItem[]> {
  return useUnchangedValue(useMemo(
    () => (work === undefined ? new Map<string, DecisionItem[]>() : decisionsByNode(decisions, cards, work)), [decisions, cards, work],
  ))
}
