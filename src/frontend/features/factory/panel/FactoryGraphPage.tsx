// The graph of the plans the factory's tree lists, with the links between them. Tree and graph share one selection: what is open as a
// page. A press on a card opens its page and lights what it is linked to.
"use client"

import { useMemo, useState, type ReactNode } from "react"
import { useUnchangedValue } from "@/components/diagram/useUnchangedItems"
import { ErrorText } from "@/components/ui/ErrorText"
import type { BrainstormRef } from "@/lib/domain/brainstorm"
import type { WorkNode } from "agent-factory/answers"
import { isOwnedBy, type PlanCard } from "./brainstormOverview"
import { currentWaveOf } from "./planGoals"
import { LazyPlanGraph } from "./planGraph/LazyPlanGraph"
import { usePlanPages, usePlanScope, type FactoryViewOf } from "./usePlanPages"

/** The graph has no goals: one is shown by its current wave, or by its plan while that is not loaded. */
function graphNodeOf(plans: readonly PlanCard[], nodeById: ReadonlyMap<string, WorkNode>, id: string): string {
  for (const { id: planId, specifications } of plans) {
    const goal = specifications.find(({ specification }) => specification.id === id)
    if (goal) return currentWaveOf(goal, nodeById)?.id ?? planId
  }
  return id
}

export function FactoryGraphPage({ brainstormRef, viewOf, origin, ownIds, openItemId, isShown, onOpenItem }: {
  brainstormRef: BrainstormRef
  viewOf: FactoryViewOf
  origin: string | null
  /** The ids the session owns records as; null for one without plans or waves. */
  ownIds: ReadonlySet<string> | null
  /** The entry whose page is open. */
  openItemId: string | null
  isShown: boolean
  onOpenItem: (id: string, title: string) => void
}): ReactNode {
  const { brainstorm, answer, work, cards, factsById, unloadedPlans } = usePlanPages(brainstormRef, origin, isShown)
  const nodeById = useMemo(() => new Map(work.nodes.map((node) => [node.id, node])), [work])
  const scope = usePlanScope(viewOf)
  // A press beside the cards unlights the selection, its page stays
  const [unlitId, setUnlitId] = useState<string | null>(null)
  if (unlitId !== null && unlitId !== openItemId) setUnlitId(null)
  const plans = cards.filter((card): card is PlanCard => card.kind === "plan")
  const listedPlans = scope === "local" && ownIds !== null ? plans.filter((card) => isOwnedBy(card, ownIds)) : plans
  const shownPlanIds = useUnchangedValue(new Set(listedPlans.map(({ id }) => id)))
  const openNodeId = openItemId === null || openItemId === unlitId ? null : graphNodeOf(plans, nodeById, openItemId)
  // Behind another tab the graph has no size to bring a card into view: it follows once it is in front
  const [selectedId, setSelectedId] = useState(openNodeId)
  if (isShown && selectedId !== openNodeId) setSelectedId(openNodeId)
  return (
    <div className="flex h-full min-h-0 flex-col bg-surface">
      {brainstorm.readError !== null && <ErrorText className="px-4 py-3">The plans could not be read: {brainstorm.readError}</ErrorText>}
      {answer !== null && (
        <div className="relative min-h-0 flex-1">
          <LazyPlanGraph work={work} factsById={factsById} shownPlanIds={shownPlanIds} selectedId={selectedId} unloadedPlans={unloadedPlans}
            onClear={() => setUnlitId(openItemId)}
            onOpen={({ id, title }) => {
              setUnlitId(null)
              onOpenItem(id, title)
            }} />
        </div>
      )}
      {answer === null && brainstorm.readError === null && <p className="px-4 py-3 text-xs text-ink-faint">{brainstorm.isMissing ? "No plans yet." : "Loading…"}</p>}
    </div>
  )
}
