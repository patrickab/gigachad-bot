// The factory's tree: what waits for the owner, what is being built and why it stands still, what comes next and what landed since
// he last looked, of all plans (Global) or the session's own (Local). What is clicked opens as a page beside the tab.
"use client"

import { useEffect, useMemo, useState, type ReactNode } from "react"
import { ChevronRight } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { ListRow } from "@/components/ui/ListRow"
import { LIBRARY_CLASS } from "@/components/ui/Library"
import { SidePanelScroll } from "@/components/ui/SidePanel"
import { ROW_SWITCH_CLASSES, ViewSwitch } from "@/components/ui/ViewSwitch"
import { useTabActive } from "@/contexts/TabContext"
import { useNowMs } from "@/hooks/useNowMs"
import { useStoredJson } from "@/hooks/useStoredJson"
import type { BrainstormRef } from "@/lib/domain/brainstorm"
import { cancelInteraction, interactionPainted, showSurface } from "@/lib/perf"
import { DEVICE_SETTINGS } from "@/lib/settings/deviceSettings"
import { cn } from "@/lib/utils"
import type { OverviewActions } from "./BrainstormRecords"
import { isAwaitingApproval, isOwnedBy, type OverviewCard } from "./brainstormOverview"
import { useCardRuns } from "./cardRuns"
import { DecidedForYouList, useDecidedForYou } from "./DecidedForYou"
import { DecideInbox } from "./DecideInbox"
import { decisionItems } from "./decideInbox"
import { listGroups, type GroupKey, type ListEntry } from "./factoryList"
import { FactoryReleaseRow } from "./FactoryRelease"
import { FastLaneRow, IdeaRow, PlanRow } from "./FactoryTree"
import type { TreeWork } from "./PlanTree"
import { fastLaneSections, shownTaskIds } from "./fastLaneCards"
import { useFastLaneTasks } from "./useFastLaneTasks"
import { useLastLook } from "./useLastLook"
import { PLAN_SCOPES, switchPlanScope, useOwnPlansFirst, usePlanPages, usePlanScope, type FactoryViewOf, type PlanPages } from "./usePlanPages"

/** The group of decisions stands beside those of the list. */
type ToggledGroup = GroupKey | "waitsForYou"
const GROUPS: Record<ToggledGroup, { title: string; isOpenAtFirst: boolean }> = {
  waitsForYou: { title: "Waits for you", isOpenAtFirst: true },
  building: { title: "Being built", isOpenAtFirst: true },
  next: { title: "Next", isOpenAtFirst: true },
  landed: { title: "Landed since you last looked", isOpenAtFirst: true },
  earlier: { title: "Landed earlier", isOpenAtFirst: false },
  ideas: { title: "Ideas", isOpenAtFirst: false },
  parked: { title: "Parked", isOpenAtFirst: false },
}

type GroupToggles = Partial<Record<ToggledGroup, boolean>>
function parseToggles(stored: unknown): GroupToggles {
  if (typeof stored !== "object" || stored === null) return {}
  return Object.fromEntries(Object.entries(stored).filter(([key, isOpen]) => key in GROUPS && typeof isOpen === "boolean"))
}

interface FactoryListProps {
  /** Opens the page of a plan, idea, goal or task. */
  onOpenItem: (id: string, title: string) => void
  /** The record or node whose page is open, marked here. */
  selectedId: string | null
}

/** The tree of the brainstorm's repository, read only while `isShown`. */
export function FactorySidebar({ brainstormRef, viewOf, ownIds, origin, isShown, error = null, planHere, onOpenAnalytics, ...items }: FactoryListProps & {
  brainstormRef: BrainstormRef
  viewOf: FactoryViewOf
  /** The ids the session owns records and tasks as; null for one without plans or waves, which gets no Local. */
  ownIds: ReadonlySet<string> | null
  /** The session's id: the brainstorm is changed as it, and "Decided for you" lists its factory decisions. Null without a started session. */
  origin: string | null
  isShown: boolean
  /** Why the overview is not up to date. */
  error?: string | null
  /** Offers to plan in the session, for one that does not yet. */
  planHere?: ReactNode
  onOpenAnalytics: () => void
}) {
  const scope = usePlanScope(viewOf)
  useOwnPlansFirst(viewOf, isShown)
  const pages = usePlanPages(brainstormRef, origin, isShown)
  return (
    <div className={cn(LIBRARY_CLASS, "flex-col")}>
      <FactoryReleaseRow isShown={isShown}>
        {ownIds !== null && <ViewSwitch label="Plans of" value={scope} onChange={(next) => switchPlanScope(viewOf, next)} options={PLAN_SCOPES} {...ROW_SWITCH_CLASSES} />}
      </FactoryReleaseRow>
      {error && <ErrorText className="px-3 py-1">Factory not updated: {error}</ErrorText>}
      <SidePanelScroll className="px-2 py-2">
        <div className="flex min-w-0 flex-col gap-3">
          {/* Keyed by repository so nothing carries over to another brainstorm */}
          <FactoryList key={brainstormRef.repo} {...items} repo={brainstormRef.repo} pages={pages} origin={origin}
            shownOwnerIds={scope === "local" ? ownIds : null} isShown={isShown} />
          {planHere}
          {origin !== null && <DecidedForYouSection origin={origin} isShown={isShown} />}
          <ListRow title="Analytics" isMuted onOpen={onOpenAnalytics} />
        </div>
      </SidePanelScroll>
    </div>
  )
}

function SectionToggle({ title, count, isOpen, onToggle, children }: {
  title: string
  count: number
  isOpen: boolean
  onToggle: () => void
  children: ReactNode
}) {
  return (
    <section aria-label={title} className="flex min-w-0 flex-col">
      <button type="button" aria-expanded={isOpen} onClick={onToggle}
        className="flex h-7 w-full min-w-0 items-center rounded text-left text-xs text-ink-subtle hover:text-ink">
        <span className="flex w-4 shrink-0 justify-center"><ChevronRight aria-hidden className={cn("h-3 w-3 text-ink-faint transition-transform", isOpen && "rotate-90")} /></span>
        <span className="min-w-0 truncate pl-2 font-medium">{title}</span>
        <span className="pl-2 tabular-nums text-ink-faint">{count}</span>
      </button>
      {isOpen && children}
    </section>
  )
}

/** Draws nothing without entries or a read error. */
function DecidedForYouSection({ origin, isShown }: { origin: string; isShown: boolean }) {
  const decided = useDecidedForYou(origin, isShown)
  const [isOpen, setIsOpen] = useState(false)
  if (decided.entries.length === 0 && decided.readError === null) return null
  return (
    <SectionToggle title="Decided for you" count={decided.entries.length} isOpen={isOpen} onToggle={() => setIsOpen(!isOpen)}>
      <DecidedForYouList entries={decided.entries} readError={decided.readError} onOverruled={decided.refresh} />
    </SectionToggle>
  )
}

/** Tells the performance records that the plans are in front, and ends `open_plans` once they are drawn. */
function usePlansRecords({ isInFront, entryCount, hasFailed }: {
  isInFront: boolean
  /** Undefined until the brainstorm is read. */
  entryCount: number | undefined
  hasFailed: boolean
}) {
  useEffect(() => {
    if (isInFront && entryCount !== undefined) return showSurface("plans", entryCount)
  }, [isInFront, entryCount])
  useEffect(() => {
    if (!isInFront) return
    if (entryCount === undefined) {
      if (hasFailed) cancelInteraction("open_plans")
    } else interactionPainted("open_plans", "shown", { count: entryCount })
  }, [isInFront, entryCount, hasFailed])
}

/** What waits for the owner, then the groups of plans, ideas and fast-lane tasks. */
export function FactoryList({ repo, pages, origin, onOpenItem, selectedId, shownOwnerIds, isShown }: FactoryListProps & {
  repo: string
  pages: PlanPages
  origin: string | null
  /** Narrows everything shown to what these sessions own; null: everything. */
  shownOwnerIds: ReadonlySet<string> | null
  /** False while mounted but hidden: the fast-lane tasks are then not read. */
  isShown: boolean
}) {
  const { brainstorm, answer, work, sections, cards: allCards, factsById } = pages
  const cardRuns = useCardRuns()
  const nowMs = useNowMs()
  const [toggles, updateToggles] = useStoredJson(DEVICE_SETTINGS.factoryPlanGroups.key, parseToggles)
  const [expandedDecisionId, setExpandedDecisionId] = useState<string | null>(null)
  const { tasks: fastLaneTasks, readAtMs } = useFastLaneTasks(repo, isShown)
  const treeWork = useMemo<TreeWork>(() => ({ work, factsById, nodeById: new Map(work.nodes.map((node) => [node.id, node])) }), [work, factsById])

  const isCardListed = (card: OverviewCard) => shownOwnerIds === null || isOwnedBy(card, shownOwnerIds)
  const decisions = decisionItems(allCards.filter(isCardListed))
  const landedMsOf = (entry: ListEntry) => entry.kind === "fastLane" ? entry.card.landedMs : factsById.get(entry.card.id)?.endedAtMs ?? null
  // A plan that waits for approval stands under "Waits for you"
  const isApprovalListed = (card: OverviewCard) => card.kind === "plan" && isAwaitingApproval(card)
  const listedSections = sections.map((section) => ({ ...section, cards: section.cards.filter((card) => isCardListed(card) && !isApprovalListed(card)) }))
  const ownTasks = fastLaneTasks.filter((task) => shownOwnerIds === null || (task.origin !== null && shownOwnerIds.has(task.origin)))
  const fastLane = fastLaneSections(ownTasks, readAtMs, shownTaskIds(allCards))
  const landings = [...listedSections.flatMap(({ key, cards }) => key === "landed" ? cards.map((card) => landedMsOf({ kind: "card", card })) : []), ...fastLane.landed.map((card) => card.landedMs)]
  const newestLandingMs = landings.reduce((newest, landedMs) => Math.max(newest ?? 0, landedMs ?? 0) || null, null)
  const lastLookMs = useLastLook(shownOwnerIds === null ? repo : `${repo}#${origin}`, isShown, newestLandingMs)
  const groups = listGroups({ sections: listedSections, fastLane, landedMsOf, lastLookMs })
  const entryCount = groups.reduce((count, { entries }) => count + entries.length, decisions.length)

  const isTabActive = useTabActive()
  const [prunedForSections, setPrunedForSections] = useState(sections)
  if (answer !== null && prunedForSections !== sections) {
    // During render, not in an effect, so a message never paints for a card already gone
    setPrunedForSections(sections)
    cardRuns.keepOnly(new Set(allCards.map((card) => card.id)))
  }
  usePlansRecords({
    isInFront: isShown && isTabActive,
    entryCount: answer === null ? undefined : entryCount,
    hasFailed: brainstorm.readError !== null || brainstorm.isMissing,
  })

  const isGroupOpen = (group: ToggledGroup) => toggles[group] ?? GROUPS[group].isOpenAtFirst
  const toggleGroup = (group: ToggledGroup) => updateToggles((latest) => ({ ...latest, [group]: !isGroupOpen(group) }))
  const actionsFor = (cardId: string): OverviewActions => ({ brainstorm, run: (action) => cardRuns.run(cardId, action), onOpenItem })
  const entryRow = (entry: ListEntry, group: GroupKey) => {
    if (entry.kind === "fastLane") return <FastLaneRow key={entry.card.id} card={entry.card} selectedId={selectedId} nowMs={nowMs} />
    const { card } = entry
    const row = { selectedId, refusal: cardRuns.refusalOf(card.id), onDismissRefusal: () => cardRuns.dismiss(card.id), actions: actionsFor(card.id) }
    if (card.kind === "idea") return <IdeaRow key={card.id} card={card} {...row} />
    return <PlanRow key={card.id} card={card} treeWork={treeWork} isOpenAtFirst={group === "building"} landedMs={landedMsOf(entry)} nowMs={nowMs} {...row} />
  }
  const isLoading = answer === null && brainstorm.readError === null && !brainstorm.isMissing
  return (
    <div className="flex min-w-0 flex-col gap-3">
      {brainstorm.readError !== null && (
        <ErrorText className="whitespace-pre-wrap break-words px-2 py-1">
          The brainstorm could not be read: {brainstorm.readError}
        </ErrorText>
      )}
      {decisions.length > 0 && (
        <SectionToggle title={GROUPS.waitsForYou.title} count={decisions.length} isOpen={isGroupOpen("waitsForYou")} onToggle={() => toggleGroup("waitsForYou")}>
          <DecideInbox items={decisions} brainstorm={brainstorm} expandedId={expandedDecisionId} onOpenPlan={onOpenItem}
            onToggle={(id) => setExpandedDecisionId((expanded) => (expanded === id ? null : id))} />
        </SectionToggle>
      )}
      {groups.map(({ key, entries }) => (
        <SectionToggle key={key} title={GROUPS[key].title} count={entries.length} isOpen={isGroupOpen(key)} onToggle={() => toggleGroup(key)}>
          {entries.map((entry) => entryRow(entry, key))}
        </SectionToggle>
      ))}
      {entryCount === 0 && (brainstorm.isMissing || answer !== null) && <p className="px-2 py-1 text-xs text-ink-faint">No plans yet.</p>}
      {isLoading && <p className="px-2 py-1 text-xs text-ink-faint">Loading the plans…</p>}
    </div>
  )
}
