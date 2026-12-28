// The page of one entry of the factory overview (./FactorySidebar): a plan's or idea's document with where the plan stands, or a wave or task that has none.
// - Tree and Graph show the whole plan the entry belongs to, with the entry in sight, the graph also the plans linked to it; Details is the entry itself
// - The document is ./BrainstormDocument; what the plan graph knows (state, links, agents, open decisions) comes from ./planGraph
// - Reads the same shared answers as the overview, only while `isShown`
// - A plan is approved and parked in its document, as on its card
"use client"

import { useMemo, useState } from "react"
import { Disclosure } from "@/components/ui/Disclosure"
import { ErrorText } from "@/components/ui/ErrorText"
import { LibraryPageHead } from "@/components/ui/Library"
import { ROW_SWITCH_CLASSES, ViewSwitch } from "@/components/ui/ViewSwitch"
import { useNowMs } from "@/hooks/useNowMs"
import { DEVICE_SETTINGS, useDeviceSetting } from "@/lib/settings/deviceSettings"
import { cn } from "@/lib/utils"
import type { BrainstormRef } from "@/lib/domain/brainstorm"
import type { WorkNode } from "agent-factory/answers"
import { useAgentWindow } from "./agentWindow"
import { READ_ONLY_HINT } from "./BrainstormCards"
import { BrainstormDocument, type PlanDiscussion } from "./BrainstormDocument"
import { documentOf, OVERVIEW_TAB, type DocumentTab, type DocumentTarget, type DocumentView } from "./brainstormDocument"
import type { PlanCard } from "./brainstormOverview"
import { useCardRuns } from "./cardRuns"
import { DecideInbox } from "./DecideInbox"
import type { DecisionItem } from "./decideInbox"
import { LazyPlanGraph } from "./planGraph/LazyPlanGraph"
import { KIND_LABELS, PlanGraphDetails } from "./planGraph/PlanGraphDetails"
import { pathTo, withLinkedPlans } from "./planGraph/planGraphModel"
import { PlanTree } from "./PlanTree"
import { UnloadedPlan } from "./UnloadedPlan"
import { coderHandle, usePlanPages } from "./usePlanPages"

const CLOCK_TICK_MS = 30_000
const NO_NODES: WorkNode[] = []
const PAGE_VIEWS = [["tree", "Tree"], ["graph", "Graph"], ["details", "Details"]] as const
type PageView = (typeof PAGE_VIEWS)[number][0]

/** The graph has no specifications: one is shown by its latest wave. */
function graphNodeOf(plan: PlanCard | undefined, id: string): string {
  return plan?.specifications.find(({ specification }) => specification.id === id)?.waves.at(-1)?.id ?? id
}

/** The tree has no waves of specifications: one is shown by its specification. */
function treePartOf(plan: PlanCard, id: string): string {
  return plan.specifications.find(({ waves }) => waves.some((wave) => wave.id === id))?.specification.id ?? id
}

export function FactoryItemPage({ brainstormRef, origin, itemId, tab = OVERVIEW_TAB, view = "details", onSelectTab, onSelectView, isShown = true, discussion = null, onOpenItem, onShowDecision }: {
  brainstormRef: BrainstormRef
  /** The session the owner's changes are made from. */
  origin: string | null
  /** The id of a plan, idea, wave or task. */
  itemId: string
  /** The part of its document that shows. */
  tab?: DocumentTab
  view?: DocumentView
  /** Shows the document on `tab`. */
  onSelectTab: (tab: DocumentTab) => void
  onSelectView?: (view: DocumentView) => void
  isShown?: boolean
  /** The chat a document's selected text is discussed with. */
  discussion?: PlanDiscussion | null
  onOpenItem: (target: DocumentTarget, title: string) => void
  onShowDecision: (decisionId: string) => void
}) {
  const { brainstorm, answer, sections, cards, factsById, markAnswered, unloadedPlans } = usePlanPages(brainstormRef, origin, isShown)
  const openAgentWindow = useAgentWindow()
  const cardRuns = useCardRuns()
  const [expandedDecisionId, setExpandedDecisionId] = useState<string | null>(null)
  const [planView, setPlanView] = useDeviceSetting(DEVICE_SETTINGS.factoryPlanView)
  const work = answer?.work
  const settledPlans = answer?.settledPlans
  const nodes = work?.nodes ?? NO_NODES
  const nowMs = useNowMs(CLOCK_TICK_MS, isShown && nodes.some(({ state }) => state === "running"))
  const node = nodes.find(({ id }) => id === itemId)
  const plan = useMemo(() => pathTo(itemId, new Map(nodes.map((each) => [each.id, each]))).at(0), [nodes, itemId])
  const document = documentOf(sections, itemId)
  const planCard = cards.find((card): card is PlanCard => card.kind === "plan" && card.id === (plan?.id ?? itemId))
  const shownPlanId = planCard?.id
  const linkedIdsAsText = useMemo(() => JSON.stringify(work && shownPlanId !== undefined ? withLinkedPlans(work, shownPlanId) : []), [work, shownPlanId])
  // The same set until its content changes, as the graph lays out anew for another
  const shownPlanIds = useMemo(() => new Set(JSON.parse(linkedIdsAsText) as string[]), [linkedIdsAsText])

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
    : coderHandle(answer, itemId)
  const renderDecisions = (items: readonly DecisionItem[]) => (
    <DecideInbox items={items} brainstorm={brainstorm} expandedId={expandedDecisionId} onAskAnswered={markAnswered} onOpenPlan={openNode}
      onToggle={(id) => setExpandedDecisionId((expanded) => (expanded === id ? null : id))} />
  )
  const unloadedPart = plan && settledPlans && plan.id in settledPlans ? <UnloadedPlan planId={plan.id} loadPlan={brainstorm.loadPlan} className="text-xs" /> : null
  const details = node && work && factsById && (
    <PlanGraphDetails key={node.id} work={work} node={node} factsById={factsById} nowMs={nowMs} onSelect={openNode}
      renderDecisions={renderDecisions} hasTitle={document === null} unloadedPart={unloadedPart} />
  )
  // Named by its plan where it is only a part of one
  const place = [node ? KIND_LABELS[node.kind] : "Idea", plan && plan.id !== itemId ? plan.title : null].filter(Boolean).join(" of ")
  // An older answer has no graph
  const workView = work === undefined ? "tree" : planView
  const pageView = planCard && view === "work" ? workView : "details"
  const selectPageView = (next: PageView) => {
    if (next !== "details") setPlanView(next)
    onSelectView?.(next === "details" ? "details" : "work")
  }
  const focusId = tab === OVERVIEW_TAB ? itemId : tab
  const openGraphNode = ({ id }: WorkNode) => {
    const handle = coderHandle(answer, id)
    if (handle !== null && openAgentWindow !== null) openAgentWindow(handle)
    else openNode(id)
  }
  return (
    <div className="flex h-full min-h-0 flex-col bg-surface">
      <LibraryPageHead place={place} actions={<>
        {agentHandle !== null && openAgentWindow !== null && <button type="button" onClick={() => openAgentWindow(agentHandle)} className="rounded-lg px-2 py-1 text-xs text-ink-muted transition-colors hover:bg-hover hover:text-ink">
          Open {agentHandle.split(":")[0]}
        </button>}
        {planCard && onSelectView && <ViewSwitch label="Show the plan as" value={pageView} onChange={selectPageView} options={work === undefined ? PAGE_VIEWS.filter(([option]) => option !== "graph") : PAGE_VIEWS} {...ROW_SWITCH_CLASSES} />}
      </>} />
      {pageView === "graph" && work && factsById && (
        <div className="relative min-h-0 flex-1">
          <LazyPlanGraph key={shownPlanId} focusPlanId={shownPlanId} work={work} factsById={factsById} shownPlanIds={shownPlanIds} unloadedPlans={unloadedPlans}
            selectedId={graphNodeOf(planCard, focusId)} onOpen={openGraphNode} />
        </div>
      )}
      {pageView === "tree" && planCard && (
        <div className="min-h-0 flex-1 overflow-y-auto px-4 pb-6 scrollbar-thin">
          <PlanTree key={planCard.id} tree={planCard.tree} planTitle={planCard.title} focusId={treePartOf(planCard, focusId)}
            unloadedPart={planCard.isLoaded ? undefined : <UnloadedPlan planId={planCard.id} loadPlan={brainstorm.loadPlan} />}
            onOpenSpecification={({ id }) => open({ documentId: planCard.id, tab: id })} />
        </div>
      )}
      {/* Hidden, not gone: a half-typed answer outlasts a look at the graph */}
      <div hidden={pageView !== "details"} className={cn("min-h-0 flex-1 overflow-y-auto pb-6 scrollbar-thin", pageView !== "details" && "hidden")}>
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
