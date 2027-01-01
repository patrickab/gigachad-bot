// The page of one entry of the factory: a plan or idea, a goal of a plan, or a task. Kept current only while `isShown`.
"use client"

import { useMemo } from "react"
import { ErrorText } from "@/components/ui/ErrorText"
import { LibraryPageHead } from "@/components/ui/Library"
import { useNowMs } from "@/hooks/useNowMs"
import type { BrainstormRef } from "@/lib/domain/brainstorm"
import { BrainstormDocument, GoalDocument, More, type PlanDiscussion } from "./BrainstormDocument"
import { documentOf } from "./brainstormDocument"
import { RefusalNotice, type OverviewActions } from "./BrainstormRecords"
import type { PlanCard } from "./brainstormOverview"
import { useCardRuns } from "./cardRuns"
import type { TreeWork } from "./PlanTree"
import { NodeMore, NodeState } from "./NodeDetails"
import { planGoals } from "./planGoals"
import { pathTo, shortTitle } from "./planGraph/planGraphModel"
import { UnloadedPlan } from "./UnloadedPlan"
import { usePlanPages } from "./usePlanPages"

const CLOCK_TICK_MS = 30_000

/** The plan `id` is, or one of its goals, waves or tasks belongs to. */
function planOf(cards: readonly PlanCard[], id: string, rootId: string | undefined): PlanCard | undefined {
  return cards.find((card) => card.id === (rootId ?? id) || card.specifications.some(({ specification }) => specification.id === id))
}

export function FactoryItemPage({ brainstormRef, origin, itemId, isShown, discussion, onOpenItem }: {
  brainstormRef: BrainstormRef
  /** The session the owner's changes are made from. */
  origin: string | null
  /** The id of a plan, idea, goal, wave or task. */
  itemId: string
  isShown: boolean
  discussion: PlanDiscussion | null
  onOpenItem: (id: string, title: string) => void
}) {
  const { brainstorm, answer, work, sections, cards, factsById } = usePlanPages(brainstormRef, origin, isShown)
  const cardRuns = useCardRuns()
  const { nodes } = work
  const nowMs = useNowMs(CLOCK_TICK_MS, isShown && nodes.some(({ state }) => state === "running"))
  const treeWork = useMemo<TreeWork>(() => ({ work, factsById, nodeById: new Map(nodes.map((node) => [node.id, node])) }), [work, factsById, nodes])
  const { nodeById } = treeWork

  if (answer === null && !brainstorm.isMissing) {
    return brainstorm.readError === null
      ? <p className="px-4 py-3 text-xs text-ink-faint">Loading…</p>
      : <ErrorText className="px-4 py-3">The plans could not be read: {brainstorm.readError}</ErrorText>
  }
  const document = documentOf(sections, itemId)
  const planCard = planOf(cards.filter((card) => card.kind === "plan"), itemId, pathTo(itemId, nodeById).at(0)?.id)
  const goals = planCard ? planGoals(planCard, work, factsById) : []
  const goal = goals.find(({ ids }) => ids.includes(itemId))
  const node = goal ? goal.wave : nodeById.get(itemId) ?? null
  if (answer === null || (document === null && !goal && !node)) return <p className="px-4 py-3 text-xs text-ink-faint">This entry is gone.</p>

  const selectNode = (id: string) => {
    const selected = nodeById.get(id)
    if (selected && id !== itemId) onOpenItem(id, shortTitle(selected))
  }
  const cardId = document?.card.id ?? planCard?.id ?? itemId
  const refusal = cardRuns.refusalOf(cardId)
  const actions: OverviewActions = { brainstorm, run: (action) => cardRuns.run(cardId, action), onOpenItem }
  const unloadedPart = planCard && !planCard.isLoaded ? <UnloadedPlan planId={planCard.id} loadPlan={brainstorm.loadPlan} className="text-xs" /> : null
  const state = node && <NodeState work={work} node={node} factsById={factsById} onSelect={selectNode} />
  const more = node && <NodeMore work={work} node={node} factsById={factsById} nowMs={nowMs} onSelect={selectNode} unloadedPart={goal ? null : unloadedPart} />
  const shared = { actions, treeWork, state, more, discussion, isShown }
  const kind = document ? document.kind === "idea" ? "Idea" : "Plan" : goal ? "Goal" : "Task"
  const place = planCard && document === null ? `${kind} of ${planCard.title}` : kind
  return (
    <div className="flex h-full min-h-0 flex-col bg-surface">
      <LibraryPageHead place={place} />
      <div className="min-h-0 flex-1 overflow-y-auto pb-6 scrollbar-thin">
        {refusal !== null && <div className="px-4 pb-2"><RefusalNotice refusal={refusal} onDismiss={() => cardRuns.dismiss(cardId)} /></div>}
        {document && (
          <BrainstormDocument {...shared} document={document} repo={brainstormRef.repo} goals={goals} />
        )}
        {!document && planCard && goal && (
          <GoalDocument {...shared} card={planCard} goal={goal} tasks={nodes.filter(({ parent }) => goal.wave !== null && parent === goal.wave.id)} unloadedPart={unloadedPart} />
        )}
        {!document && !goal && node && (
          <article aria-label={shortTitle(node)} className="flex min-w-0 flex-col gap-3 px-4 text-xs">
            <h2 className="break-words text-sm font-semibold text-ink">{shortTitle(node)}</h2>
            {state}
            <More isOpenAtFirst>{more}</More>
          </article>
        )}
      </div>
    </div>
  )
}
