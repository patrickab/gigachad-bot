// The factory overview: a repository's ideas, plans and fast-lane tasks as a grouped list (Tree) or as the plan graph (Graph),
// all of them (Global) or the session's own (Local), between what the owner has to decide and what was decided for them.
// Both switches and the open groups are kept per device, the other toggles while mounted.
"use client"

import { Fragment, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode, type RefObject } from "react"
import { ChevronRight } from "lucide-react"
import { useUnchangedValue } from "@/components/diagram/useUnchangedItems"
import { ErrorText } from "@/components/ui/ErrorText"
import { ElevationProvider } from "@/components/ui/ElevatedContainer"
import { LIBRARY_CLASS } from "@/components/ui/Library"
import { SidePanelScroll } from "@/components/ui/SidePanel"
import { ROW_SWITCH_CLASSES, ViewSwitch } from "@/components/ui/ViewSwitch"
import { useTabActive } from "@/contexts/TabContext"
import { useOpenAsks } from "@/hooks/useOpenAsks"
import type { BrainstormRef } from "@/lib/domain/brainstorm"
import type { WorkNode } from "agent-factory/answers"
import { readStorage, writeStorage } from "@/lib/storage"
import { cancelInteraction, interactionPainted, showSurface } from "@/lib/perf"
import { DEVICE_SETTINGS, useDeviceSetting } from "@/lib/settings/deviceSettings"
import { cn } from "@/lib/utils"
import { FastLaneCardView, OverviewCardView, READ_ONLY_HINT, type OverviewActions } from "./BrainstormCards"
import { OVERVIEW_TAB, type DocumentTarget } from "./brainstormDocument"
import { FactoryReleaseRow } from "./FactoryRelease"
import { DecideInbox } from "./DecideInbox"
import { DecidedForYouList, useDecidedForYou } from "./DecidedForYou"
import { useCardRuns } from "./cardRuns"
import { decisionItems } from "./decideInbox"
import { useDecisionsByNodeId } from "./decisionsByNodeId"
import { brainstormOverview, emptySection, OVERVIEW_SECTIONS, type OverviewCard, type OverviewSection, type OverviewSectionKey } from "./brainstormOverview"
import { useAgentWindow } from "./agentWindow"
import { fastLaneSections, shownTaskIds, type FastLaneCard, type FastLaneSections } from "./fastLaneCards"
import { LazyPlanGraph } from "./planGraph/LazyPlanGraph"
import { useBrainstorm, type BrainstormData } from "./useBrainstorm"
import { useFastLaneTasks } from "./useFastLaneTasks"

const PLAN_GROUPS_STORAGE_KEY = DEVICE_SETTINGS.factoryPlanGroups.key
const SECTION_CLASS = "flex w-full min-w-0 items-center gap-1 rounded px-1 py-0.5 text-left text-xs text-ink-muted hover:text-ink"

const PLAN_SCOPES = [["local", "Local"], ["global", "Global"]] as const
const PLAN_VIEWS = [["tree", "Tree"], ["graph", "Graph"]] as const
type PlanView = (typeof PLAN_VIEWS)[number][0]

type PlanGroup = "planning" | "building" | "landed"

const PLAN_GROUPS: readonly { key: PlanGroup; title: string }[] = [
  { key: "planning", title: "Planning" },
  { key: "building", title: "Building" },
  { key: "landed", title: "Landed" },
]

const GROUP_OF_SECTION: Record<OverviewSectionKey, PlanGroup> = {
  needsYou: "planning", ideas: "planning", parked: "planning", building: "building", landed: "landed",
}

/** A group's sections show as their own collapsible sections inside it; the others' cards show directly. */
const GROUPS_WITH_SECTIONS: ReadonlySet<PlanGroup> = new Set(["planning"])

const FAST_LANE_SECTIONS: Partial<Record<OverviewSectionKey, keyof FastLaneSections>> = { building: "building", landed: "landed" }

/** A section with the fast-lane cards listed after its brainstorm cards. */
interface ListedSection { section: OverviewSection; fastLaneCards: FastLaneCard[] }

type GroupOpenOverrides = Partial<Record<PlanGroup, boolean>>

function isPlanGroupOpenAtFirst(group: PlanGroup, cardCount: number): boolean {
  if (group === "building") return true
  if (group === "planning") return cardCount > 0
  return false
}

/** The owner's stored toggles; what is unreadable counts as not stored. */
function readStoredGroupOverrides(): GroupOpenOverrides {
  const stored = readStorage(PLAN_GROUPS_STORAGE_KEY)
  if (stored === null) return {}
  try {
    const parsed: unknown = JSON.parse(stored)
    if (typeof parsed !== "object" || parsed === null) return {}
    const entries = PLAN_GROUPS.flatMap(({ key }) => {
      const isOpen = (parsed as Record<string, unknown>)[key]
      return typeof isOpen === "boolean" ? [[key, isOpen] as const] : []
    })
    return Object.fromEntries(entries)
  } catch {
    return {}
  }
}

type ListedCard = { kind: "overview"; card: OverviewCard } | { kind: "fastLane"; card: FastLaneCard }

/** Null for an entry without a landing time. */
function landedMsOf(entry: ListedCard): number | null {
  if (entry.kind === "fastLane") return entry.card.landedMs
  return entry.card.kind === "plan" ? entry.card.tree.summary.span?.endedMs ?? null : null
}

/** Brainstorm cards, then fast-lane cards; Landed mixes both by landing time, newest first, untimed last. */
export function listedCards({ section, fastLaneCards }: ListedSection): ListedCard[] {
  const entries: ListedCard[] = [
    ...section.cards.map((card) => ({ kind: "overview" as const, card })),
    ...fastLaneCards.map((card) => ({ kind: "fastLane" as const, card })),
  ]
  if (section.key !== "landed") return entries
  return entries.toSorted((first, second) => (landedMsOf(second) ?? -Infinity) - (landedMsOf(first) ?? -Infinity))
}

const cardCountOf = (listed: readonly ListedSection[]): number =>
  listed.reduce((count, { section, fastLaneCards }) => count + section.cards.length + fastLaneCards.length, 0)

/** The factory overview of the brainstorm's repository, read only while `isShown`. */
export function FactorySidebar({ brainstormRef, hasBrainstorm, origin, otherOwnIds = NO_IDS, isShown, error = null, planHere, pages, ...items }: {
  brainstormRef: BrainstormRef
  /** Whether the session itself plans; else the repository's plans show in full. */
  hasBrainstorm: boolean
  /** The session's id: the brainstorm is changed as it, and "Decided for you" lists its factory decisions. Null without a started session. */
  origin: string | null
  /** Further ids the session's records and tasks may carry as their owner. */
  otherOwnIds?: readonly string[]
  isShown: boolean
  /** Why the overview is not up to date. */
  error?: string | null
  /** Offers to plan in the session, for one that does not yet. */
  planHere?: ReactNode
  /** The buttons of the factory's other pages. */
  pages?: ReactNode
} & Pick<FactoryBrainstormProps, "onOpenItem" | "selectedId" | "revealDecisionId" | "onRevealed">) {
  const scroller = useRef<HTMLDivElement>(null)
  const [planScope, setPlanScope] = useDeviceSetting(DEVICE_SETTINGS.factoryPlanScope)
  const [planView, setPlanView] = useDeviceSetting(DEVICE_SETTINGS.factoryPlanView)
  const ownIds = useMemo(() => (origin === null || !hasBrainstorm ? null : new Set([origin, ...otherOwnIds])), [origin, hasBrainstorm, otherOwnIds])
  const brainstorm = useBrainstorm(brainstormRef, origin, isShown)
  return (
    <div className={cn(LIBRARY_CLASS, "flex-col")}>
      <FactoryReleaseRow isShown={isShown}>
        {brainstorm.brainstorm?.work !== undefined && <ViewSwitch label="Show plans as" value={planView} onChange={setPlanView} options={PLAN_VIEWS} {...ROW_SWITCH_CLASSES} />}
        {ownIds !== null && <ViewSwitch label="Plans of" value={planScope} onChange={setPlanScope} options={PLAN_SCOPES} {...ROW_SWITCH_CLASSES} />}
        <span className="ml-auto flex items-center">{pages}</span>
      </FactoryReleaseRow>
      {error && <ErrorText className="px-3 py-1">Factory not updated: {error}</ErrorText>}
      {/* A grid stretches its content to the height, which the plan graph fills */}
      <SidePanelScroll className="grid grid-cols-[minmax(0,1fr)] px-2 py-2" scrollerRef={scroller}>
        <div className="flex min-h-full min-w-0 flex-col gap-3">
          {/* Keyed by repository so nothing carries over to another brainstorm */}
          <ElevationProvider base={2}><FactoryBrainstorm key={brainstormRef.repo} {...items} repo={brainstormRef.repo} brainstorm={brainstorm} scrollerRef={scroller}
            shownOwnerIds={planScope === "local" ? ownIds : null} view={planView} isShown={isShown} /></ElevationProvider>
          {planHere}
          <DecidedForYouSection origin={origin} isShown={isShown} />
        </div>
      </SidePanelScroll>
    </div>
  )
}

function SectionToggle({ title, count, isOpen, onToggle, children }: {
  title: string
  count?: number
  isOpen: boolean
  onToggle: () => void
  children: ReactNode
}) {
  return (
    <section aria-label={title} className="flex min-w-0 flex-col gap-2">
      <button type="button" aria-expanded={isOpen} onClick={onToggle} className={SECTION_CLASS}>
        <ChevronRight aria-hidden className={cn("h-3 w-3 shrink-0 text-ink-faint transition-transform", isOpen && "rotate-90")} />
        <span className="font-medium text-ink-subtle">{title}</span>
        {count !== undefined && <span className="tabular-nums text-ink-faint">{count}</span>}
      </button>
      {isOpen && children}
    </section>
  )
}

const NO_IDS: readonly string[] = []

/** Draws nothing without entries or a read error. */
function DecidedForYouSection({ origin, isShown }: { origin: string | null; isShown: boolean }) {
  const decided = useDecidedForYou(origin, isShown)
  const [isOpen, setIsOpen] = useState(false)
  if (decided.entries.length === 0 && decided.readError === null) return null
  return (
    <div className="pt-3">
      <SectionToggle title="Decided for you" count={decided.entries.length} isOpen={isOpen} onToggle={() => setIsOpen(!isOpen)}>
        <DecidedForYouList entries={decided.entries} readError={decided.readError} onOverruled={decided.refresh} />
      </SectionToggle>
    </div>
  )
}

const isOwnedBy = (card: OverviewCard, ownerIds: ReadonlySet<string>): boolean =>
  ((card.kind === "idea" ? card.idea : card.plan).sessions ?? []).some((session) => ownerIds.has(session))

/** The plans of `cards` that `ownerIds` own; null: every plan. */
function planIdsOwnedBy(cards: readonly OverviewCard[], ownerIds: ReadonlySet<string> | null): ReadonlySet<string> {
  const shownPlans = cards.filter((card) => card.kind === "plan" && (ownerIds === null || isOwnedBy(card, ownerIds)))
  return new Set(shownPlans.map((card) => card.id))
}

/** Tells the performance records that the plans are in front, and ends `open_plans` once they are drawn. */
function usePlansRecords({ isInFront, entryCount, isDrawn, hasFailed }: {
  isInFront: boolean
  /** Undefined until the brainstorm is read. */
  entryCount: number | undefined
  isDrawn: boolean
  hasFailed: boolean
}) {
  useEffect(() => {
    if (isInFront && entryCount !== undefined) return showSurface("plans", entryCount)
  }, [isInFront, entryCount])
  useEffect(() => {
    if (!isInFront) return
    if (entryCount === undefined) {
      if (hasFailed) cancelInteraction("open_plans")
    } else if (isDrawn) interactionPainted("open_plans", "shown", { count: entryCount })
  }, [isInFront, entryCount, isDrawn, hasFailed])
}

interface FactoryBrainstormProps {
  repo: string
  brainstorm: BrainstormData
  /** The scrolling element around the overview. */
  scrollerRef: RefObject<HTMLDivElement | null>
  /** Opens a plan's or idea's document, or the page of a wave or task. */
  onOpenItem: (target: DocumentTarget, title: string) => void
  /** The record or node whose page is open, marked here. */
  selectedId?: string | null
  /** A decision to expand and scroll to, once the brainstorm is read; `onRevealed` tells that it was. */
  revealDecisionId?: string | null
  onRevealed?: () => void
  /** Narrows everything shown to what these sessions own; null: everything. */
  shownOwnerIds?: ReadonlySet<string> | null
  /** `graph` falls back to the list while the answer has no `work`. */
  view?: PlanView
  /** False while mounted but hidden: the fast-lane tasks and the open asks are then not read. */
  isShown?: boolean
}

/** The Decide inbox, then the brainstorm's groups of cards or its plan graph. */
export function FactoryBrainstorm({
  repo, brainstorm, scrollerRef, onOpenItem, selectedId = null, revealDecisionId = null, onRevealed, shownOwnerIds = null, view = "tree", isShown = true,
}: FactoryBrainstormProps) {
  const openAgentWindow = useAgentWindow()
  const cardRuns = useCardRuns()
  const [sectionOpenOverrides, setSectionOpenOverrides] = useState<Partial<Record<OverviewSectionKey, boolean>>>({})
  const [groupOpenOverrides, setGroupOpenOverrides] = useState<GroupOpenOverrides>(readStoredGroupOverrides)
  const [decideOpenOverrides, setDecideOpenOverrides] = useState<Partial<Record<PlanView, boolean>>>({})
  const [isGraphVisited, setIsGraphVisited] = useState(false)
  const [expandedDecisionId, setExpandedDecisionId] = useState<string | null>(null)
  const pendingRevealDecisionId = useRef<string | null>(null)
  const answer = brainstorm.brainstorm
  const sections = useMemo(() => (answer === null ? [] : brainstormOverview(answer)), [answer])
  const { tasks: fastLaneTasks, readAtMs } = useFastLaneTasks(repo, isShown)
  const allCards = useMemo(() => sections.flatMap((section) => section.cards), [sections])
  const fastLane = useMemo(
    () => fastLaneSections(
      shownOwnerIds === null ? fastLaneTasks : fastLaneTasks.filter(({ origin: owner }) => owner !== null && shownOwnerIds.has(owner)),
      readAtMs, shownTaskIds(allCards),
    ), [fastLaneTasks, readAtMs, allCards, shownOwnerIds],
  )
  const { asks, markAnswered } = useOpenAsks({ isShown })
  const decisions = useMemo(() => (shownOwnerIds === null ? decisionItems(allCards, asks) : decisionItems(
    allCards.filter((card) => isOwnedBy(card, shownOwnerIds)),
    // Asks of waves and tasks name no session and must not go unseen
    asks.filter(({ asker }) => !asker.session || shownOwnerIds.has(asker.session)),
  )), [allCards, asks, shownOwnerIds])
  const listedSections = useMemo(() => OVERVIEW_SECTIONS.flatMap((key): ListedSection[] => {
    const wholeSection = sections.find((candidate) => candidate.key === key) ?? emptySection(key)
    const section = shownOwnerIds === null
      ? wholeSection
      : { ...wholeSection, cards: wholeSection.cards.filter((card) => isOwnedBy(card, shownOwnerIds)) }
    const fastLaneKey = FAST_LANE_SECTIONS[key]
    const fastLaneCards = fastLaneKey === undefined ? [] : fastLane[fastLaneKey]
    return section.cards.length + fastLaneCards.length > 0 ? [{ section, fastLaneCards }] : []
  }), [sections, fastLane, shownOwnerIds])
  const shownPlanIds = useUnchangedValue(useMemo(() => planIdsOwnedBy(allCards, shownOwnerIds), [allCards, shownOwnerIds]))
  const isTabActive = useTabActive()
  const [isGraphDrawn, setIsGraphDrawn] = useState(false)
  const markGraphDrawn = useCallback(() => setIsGraphDrawn(true), [])
  const [prunedForSections, setPrunedForSections] = useState(sections)
  if (answer !== null && prunedForSections !== sections) {
    // During render, not in an effect, so a message never paints for a card already gone
    setPrunedForSections(sections)
    cardRuns.keepOnly(new Set(sections.flatMap((section) => section.cards.map((card) => card.id))))
  }
  const isLoading = answer === null && brainstorm.readError === null && !brainstorm.isMissing
  // The plan graph lays out anew for each new object it is given
  const work = useUnchangedValue(answer?.work)
  const graphNodes = useUnchangedValue(answer?.graph.nodes)
  const settledPlans = useUnchangedValue(answer?.settledPlans)
  const { loadPlan } = brainstorm
  const unloadedPlans = useMemo(() => (settledPlans === undefined ? null : { settledById: settledPlans, loadPlan }), [settledPlans, loadPlan])
  const decisionsByNodeId = useDecisionsByNodeId(decisions, allCards, work)
  const shownView: PlanView = work === undefined ? "tree" : view
  const isGraphShown = shownView === "graph"
  // Once visited the graph stays mounted, so its camera survives the list
  if (isGraphShown && isShown && !isGraphVisited) setIsGraphVisited(true)
  usePlansRecords({
    isInFront: isShown && isTabActive,
    entryCount: answer === null ? undefined : cardCountOf(listedSections),
    isDrawn: !isGraphShown || isGraphDrawn,
    hasFailed: brainstorm.readError !== null || brainstorm.isMissing,
  })
  const isDecideOpen = decideOpenOverrides[shownView] ?? shownView === "tree"
  const setIsDecideOpen = useCallback((isOpen: boolean) =>
    setDecideOpenOverrides((overrides) => ({ ...overrides, [shownView]: isOpen })), [shownView])

  useEffect(() => writeStorage(PLAN_GROUPS_STORAGE_KEY, JSON.stringify(groupOpenOverrides)), [groupOpenOverrides])
  useLayoutEffect(() => {
    const decisionId = pendingRevealDecisionId.current
    if (decisionId === null) return
    pendingRevealDecisionId.current = null
    scrollerRef.current?.querySelector(`[data-decision-id="${decisionId}"]`)?.scrollIntoView?.({ block: "nearest" })
  })

  const isSectionOpen = (section: OverviewSection) => sectionOpenOverrides[section.key] ?? section.isOpenAtFirst
  const setSectionOpen = (key: OverviewSectionKey, isOpen: boolean) =>
    setSectionOpenOverrides((overrides) => ({ ...overrides, [key]: isOpen }))
  const sectionsOf = (group: PlanGroup) => listedSections.filter(({ section }) => GROUP_OF_SECTION[section.key] === group)
  const setGroupOpen = (group: PlanGroup, isOpen: boolean) =>
    setGroupOpenOverrides((overrides) => ({ ...overrides, [group]: isOpen }))
  const showDecision = useCallback((decisionId: string) => {
    pendingRevealDecisionId.current = decisionId
    setIsDecideOpen(true)
    setExpandedDecisionId(decisionId)
  }, [setIsDecideOpen])
  const [seenReveal, setSeenReveal] = useState<string | null>(null)
  if (revealDecisionId !== seenReveal) {
    setSeenReveal(revealDecisionId)
    if (revealDecisionId !== null) {
      setIsDecideOpen(true)
      setExpandedDecisionId(revealDecisionId)
    }
  }
  useEffect(() => {
    if (revealDecisionId === null || answer === null) return
    pendingRevealDecisionId.current = revealDecisionId
    // Renders again without the request, and that render scrolls to the row
    onRevealed?.()
  }, [revealDecisionId, answer, onRevealed])
  const toggleDecision = (decisionId: string) => setExpandedDecisionId((expanded) => (expanded === decisionId ? null : decisionId))
  const openDocument = (target: DocumentTarget) => onOpenItem(target, allCards.find((card) => card.id === target.documentId)?.title ?? "")
  const openPlan = (planId: string) => openDocument({ documentId: planId, tab: OVERVIEW_TAB })
  const openNode = ({ kind, id, title }: WorkNode) => {
    const isStartedTask = kind === "task" && Boolean(answer?.graph.nodes.find((node) => node.id === id)?.span)
    if (isStartedTask && openAgentWindow !== null) openAgentWindow(`coder:${id}`)
    else onOpenItem({ documentId: id, tab: OVERVIEW_TAB }, title)
  }
  const actionsFor = (card: OverviewCard): OverviewActions => ({
    brainstorm,
    run: (action) => cardRuns.run(card.id, action),
    onOpenPlanDetail: (planStore) => openAgentWindow?.(`architect:${planStore}`),
    onOpenDocument: openDocument,
    onShowDecision: showDecision,
  })
  return (
    <div className={cn("flex min-w-0 flex-col", isGraphShown && "grow")}>
      {brainstorm.readError !== null && (
        <ErrorText className="whitespace-pre-wrap break-words px-2 py-1">
          The brainstorm could not be read: {brainstorm.readError}
        </ErrorText>
      )}
        {brainstorm.isReadOnly && answer !== null && <p className="px-2 pt-1 text-xs text-ink-faint">{READ_ONLY_HINT}</p>}
        <div className="flex min-w-0 flex-col gap-3 pt-1">
          {decisions.length > 0 && (
            <SectionToggle title="Decide" count={decisions.length} isOpen={isDecideOpen} onToggle={() => setIsDecideOpen(!isDecideOpen)}>
              <DecideInbox items={decisions} brainstorm={brainstorm} expandedId={expandedDecisionId} onToggle={toggleDecision}
                onOpenPlan={openPlan} onAskAnswered={markAnswered} />
            </SectionToggle>
          )}
          {/* Empty groups before the first answer would read as "no plans" */}
          {shownView === "tree" && !isLoading && PLAN_GROUPS.map(({ key: group, title }) => {
            const groupSections = sectionsOf(group)
            const cardCount = cardCountOf(groupSections)
            const isOpen = groupOpenOverrides[group] ?? isPlanGroupOpenAtFirst(group, cardCount)
            // Only for what is open: sorting and drawing a card builds its plan's tree
            const sectionCards = (listed: ListedSection) => <>
              {listedCards(listed).map(({ kind, card }) => kind === "fastLane"
                ? <FastLaneCardView key={card.id} card={card} />
                : <OverviewCardView key={card.id} isShown={card.id === selectedId} card={card} refusal={cardRuns.refusalOf(card.id)} onDismissRefusal={() => cardRuns.dismiss(card.id)} actions={actionsFor(card)} />)}
            </>
            return (
              <SectionToggle key={group} title={title} count={cardCount} isOpen={isOpen} onToggle={() => setGroupOpen(group, !isOpen)}>
                {isOpen && (GROUPS_WITH_SECTIONS.has(group)
                  ? groupSections.map((listed) => {
                    const isSectionShown = isSectionOpen(listed.section)
                    return (
                      <div key={listed.section.key} className="pl-3">
                        <SectionToggle title={listed.section.title} count={cardCountOf([listed])} isOpen={isSectionShown}
                          onToggle={() => setSectionOpen(listed.section.key, !isSectionShown)}>
                          {isSectionShown && sectionCards(listed)}
                        </SectionToggle>
                      </div>
                    )
                  })
                  : groupSections.map((listed) => <Fragment key={listed.section.key}>{sectionCards(listed)}</Fragment>))}
              </SectionToggle>
            )
          })}
        </div>
      {work !== undefined && graphNodes !== undefined && isGraphVisited && (
        // A box grown inside a scrolling column gives a definite height, which the surface needs, only to positioned content
        <div hidden={!isGraphShown} className={cn("relative -mx-2 -mb-3 mt-1 min-h-96 grow", !isGraphShown && "hidden")}>
          <div className="absolute inset-0">
            <LazyPlanGraph work={work} graphNodes={graphNodes} shownPlanIds={shownPlanIds} selectedId={selectedId} onOpen={openNode}
              decisionsByNodeId={decisionsByNodeId} unloadedPlans={unloadedPlans} onDrawn={markGraphDrawn} />
          </div>
        </div>
      )}
      {brainstorm.isMissing && <p className="px-2 py-1 text-xs text-ink-faint">This repository has no plans yet.</p>}
      {isLoading && (
        <p className="px-2 py-1 text-xs text-ink-faint">Loading the brainstorm…</p>
      )}
    </div>
  )
}
