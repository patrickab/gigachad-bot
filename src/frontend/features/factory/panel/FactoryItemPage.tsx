// The page of one entry of the factory overview (./FactorySidebar): a plan's or idea's document with where the plan stands, or a wave or task that has none.
// - The document is ./BrainstormDocument; what the plan graph knows (state, links, agents, open decisions) comes from ./planGraph
// - Reads the same shared answers as the overview, only while `isShown`
// - A plan is approved and parked in its document, as on its card
"use client"

import { useMemo, useState } from "react"
import { Disclosure } from "@/components/ui/Disclosure"
import { ErrorText } from "@/components/ui/ErrorText"
import { LibraryPageHead } from "@/components/ui/Library"
import { useNowMs } from "@/hooks/useNowMs"
import { useOpenAsks } from "@/hooks/useOpenAsks"
import type { BrainstormRef } from "@/lib/domain/brainstorm"
import type { WorkNode } from "agent-factory/answers"
import { useAgentWindow } from "./agentWindow"
import { READ_ONLY_HINT } from "./BrainstormCards"
import { BrainstormDocument, type PlanDiscussion } from "./BrainstormDocument"
import { documentOf, OVERVIEW_TAB, type DocumentTab, type DocumentTarget } from "./brainstormDocument"
import { brainstormOverview } from "./brainstormOverview"
import { useCardRuns } from "./cardRuns"
import { DecideInbox } from "./DecideInbox"
import { decisionItems, type DecisionItem } from "./decideInbox"
import { useDecisionsByNodeId } from "./decisionsByNodeId"
import { KIND_LABELS, PlanGraphDetails } from "./planGraph/PlanGraphDetails"
import { nodeFacts, pathTo } from "./planGraph/planGraphModel"
import { UnloadedPlan } from "./UnloadedPlan"
import { useBrainstorm } from "./useBrainstorm"

const CLOCK_TICK_MS = 30_000
const NO_NODES: WorkNode[] = []

export function FactoryItemPage({ brainstormRef, origin, itemId, tab = OVERVIEW_TAB, onSelectTab, isShown = true, discussion = null, onOpenItem, onShowDecision }: {
  brainstormRef: BrainstormRef
  /** The session the owner's changes are made from. */
  origin: string | null
  /** The id of a plan, idea, wave or task. */
  itemId: string
  /** The part of its document that shows. */
  tab?: DocumentTab
  onSelectTab: (tab: DocumentTab) => void
  isShown?: boolean
  /** The chat a document's selected text is discussed with. */
  discussion?: PlanDiscussion | null
  onOpenItem: (target: DocumentTarget, title: string) => void
  onShowDecision: (decisionId: string) => void
}) {
  const brainstorm = useBrainstorm(brainstormRef, origin, isShown)
  const openAgentWindow = useAgentWindow()
  const cardRuns = useCardRuns()
  const [expandedDecisionId, setExpandedDecisionId] = useState<string | null>(null)
  const { asks, markAnswered } = useOpenAsks({ isShown })
  const answer = brainstorm.brainstorm
  const sections = useMemo(() => (answer === null ? [] : brainstormOverview(answer)), [answer])
  const cards = useMemo(() => sections.flatMap((section) => section.cards), [sections])
  const decisions = useMemo(() => decisionItems(cards, asks), [cards, asks])
  const work = answer?.work
  const decisionsByNodeId = useDecisionsByNodeId(decisions, cards, work)
  const settledPlans = answer?.settledPlans
  const factsById = useMemo(
    () => (work ? nodeFacts(work, answer?.graph.nodes ?? [], decisionsByNodeId, settledPlans) : null), [work, answer, decisionsByNodeId, settledPlans],
  )
  const nodes = work?.nodes ?? NO_NODES
  const nowMs = useNowMs(CLOCK_TICK_MS, isShown && nodes.some(({ state }) => state === "running"))
  const node = nodes.find(({ id }) => id === itemId)
  const plan = useMemo(() => pathTo(itemId, new Map(nodes.map((each) => [each.id, each]))).at(0), [nodes, itemId])
  const document = documentOf(sections, itemId)

  if (answer === null && !brainstorm.isMissing) {
    return brainstorm.readError === null
      ? <p className="px-4 py-3 text-xs text-ink-faint">Loading…</p>
      : <ErrorText className="px-4 py-3">The plans could not be read: {brainstorm.readError}</ErrorText>
  }
  if (answer === null || (document === null && !node)) return <p className="px-4 py-3 text-xs text-ink-faint">This entry is gone.</p>

  const open = (target: DocumentTarget) => {
    // The page of this document is already here
    if (target.documentId === itemId) return onSelectTab(target.tab)
    onOpenItem(target, nodes.find(({ id }) => id === target.documentId)?.title ?? cards.find(({ id }) => id === target.documentId)?.title ?? "")
  }
  const openNode = (id: string) => open({ documentId: id, tab: OVERVIEW_TAB })
  const agentHandle = node?.kind === "wave" ? `orchestrator:${node.id}`
    : node?.kind === "task" && answer.graph.nodes.find(({ id }) => id === node.id)?.span ? `coder:${node.id}` : null
  const renderDecisions = (items: readonly DecisionItem[]) => (
    <DecideInbox size="press" items={items} brainstorm={brainstorm} expandedId={expandedDecisionId} onAskAnswered={markAnswered} onOpenPlan={openNode}
      onToggle={(id) => setExpandedDecisionId((expanded) => (expanded === id ? null : id))} />
  )
  const unloadedPart = plan && settledPlans && plan.id in settledPlans ? <UnloadedPlan planId={plan.id} loadPlan={brainstorm.loadPlan} className="text-xs" /> : null
  const details = node && work && factsById && (
    <PlanGraphDetails key={node.id} work={work} node={node} factsById={factsById} nowMs={nowMs} onSelect={openNode}
      renderDecisions={renderDecisions} hasTitle={document === null} unloadedPart={unloadedPart} />
  )
  // Named by its plan where it is only a part of one
  const place = [node ? KIND_LABELS[node.kind] : "Idea", plan && plan.id !== itemId ? plan.title : null].filter(Boolean).join(" of ")
  return (
    <div className="flex h-full min-h-0 flex-col bg-surface">
      <LibraryPageHead place={place} actions={agentHandle !== null && openAgentWindow !== null && (
        <button type="button" onClick={() => openAgentWindow(agentHandle)} className="rounded-lg px-2 py-1 text-xs text-ink-muted transition-colors hover:bg-hover hover:text-ink">
          Open {agentHandle.split(":")[0]}
        </button>
      )} />
      <div className="min-h-0 flex-1 overflow-y-auto pb-6 scrollbar-thin">
        {brainstorm.isReadOnly && <p className="px-4 pb-2 text-xs text-ink-faint">{READ_ONLY_HINT}</p>}
        {document === null ? <div className="px-4">{details}</div> : (
          <BrainstormDocument document={document} tab={tab} onSelectTab={onSelectTab} refusal={cardRuns.refusalOf(itemId)} onDismissRefusal={() => cardRuns.dismiss(itemId)}
            discussion={discussion} isShown={isShown}
            belowHeader={details && <Disclosure summary="State, links and agents">{details}</Disclosure>}
            actions={{
              brainstorm,
              run: (action) => cardRuns.run(itemId, action),
              onOpenPlanDetail: (store) => openAgentWindow?.(`architect:${store}`),
              onOpenDocument: open,
              onShowDecision,
            }} />
        )}
      </div>
    </div>
  )
}
