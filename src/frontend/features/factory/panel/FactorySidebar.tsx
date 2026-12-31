// The factory overview in a slim sidebar: a repository's ideas, plans and fast-lane tasks as grouped cards, all of them (Global)
// or the session's own (Local), between what the owner has to decide and what was decided for them. What is clicked opens as a
// page beside the tab. The last switch and the open groups are kept per device, the other toggles while mounted.
"use client"

import { Fragment, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode, type RefObject } from "react"
import { ChevronRight } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { ElevationProvider } from "@/components/ui/ElevatedContainer"
import { LIBRARY_CLASS } from "@/components/ui/Library"
import { SidePanelScroll } from "@/components/ui/SidePanel"
import { ROW_SWITCH_CLASSES, ViewSwitch } from "@/components/ui/ViewSwitch"
import { useTabActive } from "@/contexts/TabContext"
import type { BrainstormRef } from "@/lib/domain/brainstorm"
import { readStorage, writeStorage } from "@/lib/storage"
import { cancelInteraction, interactionPainted, showSurface } from "@/lib/perf"
import { DEVICE_SETTINGS, readDeviceSetting, writeDeviceSetting } from "@/lib/settings/deviceSettings"
import { cn } from "@/lib/utils"
import { FastLaneCardView, OverviewCardView, READ_ONLY_HINT, type OverviewActions } from "./BrainstormCards"
import { OVERVIEW_TAB, type DocumentTarget } from "./brainstormDocument"
import { FactoryReleaseRow } from "./FactoryRelease"
import { DecideInbox } from "./DecideInbox"
import { DecidedForYouList, useDecidedForYou } from "./DecidedForYou"
import { useCardRuns } from "./cardRuns"
import { decisionItems, type DecisionItem } from "./decideInbox"
import { brainstormOverview, emptySection, isOwnedBy, OVERVIEW_SECTIONS, type OverviewCard, type OverviewSection, type OverviewSectionKey } from "./brainstormOverview"
import { useAgentWindow } from "./agentWindow"
import { fastLaneSections, shownTaskIds, type FastLaneCard, type FastLaneSections } from "./fastLaneCards"
import { useBrainstorm, type BrainstormData } from "./useBrainstorm"
import { useFastLaneTasks } from "./useFastLaneTasks"
import { PLAN_SCOPES, type PlanScope } from "./usePlanPages"

const PLAN_GROUPS_STORAGE_KEY = DEVICE_SETTINGS.factoryPlanGroups.key
const SECTION_CLASS = "flex w-full min-w-0 items-center gap-1 rounded px-1 py-0.5 text-left text-xs text-ink-muted hover:text-ink"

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
export function FactorySidebar({ brainstormRef, isFactorySession, firstScope, origin, otherOwnIds = NO_IDS, isShown, error = null, planHere, ...items }: {
  brainstormRef: BrainstormRef
  /** Whether the session has plans or waves of its own; else the repository's plans show in full. */
  isFactorySession: boolean
  /** Whose plans show until the user switches; else what they last switched to. */
  firstScope?: PlanScope
  /** The session's id: the brainstorm is changed as it, and "Decided for you" lists its factory decisions. Null without a started session. */
  origin: string | null
  /** Further ids the session's records and tasks may carry as their owner. */
  otherOwnIds?: readonly string[]
  isShown: boolean
  /** Why the overview is not up to date. */
  error?: string | null
  /** Offers to plan in the session, for one that does not yet. */
  planHere?: ReactNode
} & Pick<FactoryBrainstormProps, "onOpenItem" | "selectedId" | "revealDecisionId" | "onRevealed">) {
  const scroller = useRef<HTMLDivElement>(null)
  // Held here: a project's factory and a session's can be open at once
  const [planScope, setPlanScope] = useState<PlanScope>(() => firstScope ?? readDeviceSetting(DEVICE_SETTINGS.factoryPlanScope))
  const switchPlanScope = (scope: PlanScope) => {
    setPlanScope(scope)
    writeDeviceSetting(DEVICE_SETTINGS.factoryPlanScope, scope)
  }
  const ownIds = useMemo(() => (origin === null || !isFactorySession ? null : new Set([origin, ...otherOwnIds])), [origin, isFactorySession, otherOwnIds])
  const brainstorm = useBrainstorm(brainstormRef, origin, isShown)
  return (
    <div className={cn(LIBRARY_CLASS, "flex-col")}>
      <FactoryReleaseRow isShown={isShown}>
        {ownIds !== null && <ViewSwitch label="Plans of" value={planScope} onChange={switchPlanScope} options={PLAN_SCOPES} {...ROW_SWITCH_CLASSES} />}
      </FactoryReleaseRow>
      {error && <ErrorText className="px-3 py-1">Factory not updated: {error}</ErrorText>}
      <SidePanelScroll className="px-2 py-2" scrollerRef={scroller}>
        <div className="flex min-w-0 flex-col gap-3">
          {/* Keyed by repository so nothing carries over to another brainstorm */}
          <ElevationProvider base={2}><FactoryBrainstorm key={brainstormRef.repo} {...items} repo={brainstormRef.repo} brainstorm={brainstorm} scrollerRef={scroller}
            shownOwnerIds={planScope === "local" ? ownIds : null} onShowAll={() => setPlanScope("global")} isShown={isShown} /></ElevationProvider>
          {planHere}
          {origin !== null && <DecidedForYouSection origin={origin} isShown={isShown} />}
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
function DecidedForYouSection({ origin, isShown }: { origin: string; isShown: boolean }) {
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

interface FactoryBrainstormProps {
  repo: string
  brainstorm: BrainstormData
  /** The scrolling element around the overview. */
  scrollerRef: RefObject<HTMLDivElement | null>
  /** Opens a plan's or idea's document, or the page of a wave or task. */
  onOpenItem: (target: DocumentTarget, title: string) => void
  /** The record or node whose page is open, marked here. */
  selectedId: string | null
  /** A decision to expand and scroll to, once the brainstorm is read; `onRevealed` tells that it was. */
  revealDecisionId: string | null
  onRevealed: () => void
  /** Narrows everything shown to what these sessions own; null: everything. */
  shownOwnerIds: ReadonlySet<string> | null
  /** Asks for everything: the decision to reveal belongs to none of `shownOwnerIds`. */
  onShowAll: () => void
  /** False while mounted but hidden: the fast-lane tasks are then not read. */
  isShown: boolean
}

/** The Decide inbox, then the brainstorm's groups of cards. */
export function FactoryBrainstorm({
  repo, brainstorm, scrollerRef, onOpenItem, selectedId, revealDecisionId, onRevealed, shownOwnerIds, onShowAll, isShown,
}: FactoryBrainstormProps) {
  const openAgentWindow = useAgentWindow()
  const cardRuns = useCardRuns()
  const [sectionOpenOverrides, setSectionOpenOverrides] = useState<Partial<Record<OverviewSectionKey, boolean>>>({})
  const [groupOpenOverrides, setGroupOpenOverrides] = useState<GroupOpenOverrides>(readStoredGroupOverrides)
  const [isDecideOpen, setIsDecideOpen] = useState(true)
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
  const decisions = useMemo(
    () => decisionItems(shownOwnerIds === null ? allCards : allCards.filter((card) => isOwnedBy(card, shownOwnerIds))),
    [allCards, shownOwnerIds],
  )
  const listedSections = useMemo(() => OVERVIEW_SECTIONS.flatMap((key): ListedSection[] => {
    const wholeSection = sections.find((candidate) => candidate.key === key) ?? emptySection(key)
    const section = shownOwnerIds === null
      ? wholeSection
      : { ...wholeSection, cards: wholeSection.cards.filter((card) => isOwnedBy(card, shownOwnerIds)) }
    const fastLaneKey = FAST_LANE_SECTIONS[key]
    const fastLaneCards = fastLaneKey === undefined ? [] : fastLane[fastLaneKey]
    return section.cards.length + fastLaneCards.length > 0 ? [{ section, fastLaneCards }] : []
  }), [sections, fastLane, shownOwnerIds])
  const isTabActive = useTabActive()
  const [prunedForSections, setPrunedForSections] = useState(sections)
  if (answer !== null && prunedForSections !== sections) {
    // During render, not in an effect, so a message never paints for a card already gone
    setPrunedForSections(sections)
    cardRuns.keepOnly(new Set(sections.flatMap((section) => section.cards.map((card) => card.id))))
  }
  const isLoading = answer === null && brainstorm.readError === null && !brainstorm.isMissing
  usePlansRecords({
    isInFront: isShown && isTabActive,
    entryCount: answer === null ? undefined : cardCountOf(listedSections),
    hasFailed: brainstorm.readError !== null || brainstorm.isMissing,
  })
  useEffect(() => { writeStorage(PLAN_GROUPS_STORAGE_KEY, JSON.stringify(groupOpenOverrides)) }, [groupOpenOverrides])
  useLayoutEffect(() => {
    const decisionId = pendingRevealDecisionId.current
    if (decisionId === null) return
    pendingRevealDecisionId.current = null
    scrollerRef.current?.querySelector(`[data-decision-id="${decisionId}"]`)?.scrollIntoView({ block: "nearest" })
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
    const isRevealed = ({ id }: DecisionItem) => id === revealDecisionId
    const isOfOtherOwner = !decisions.some(isRevealed) && decisionItems(allCards).some(isRevealed)
    // Runs again with every decision listed
    if (isOfOtherOwner) return onShowAll()
    pendingRevealDecisionId.current = revealDecisionId
    // Renders again without the request, and that render scrolls to the row
    onRevealed()
  }, [revealDecisionId, answer, decisions, allCards, onShowAll, onRevealed])
  const toggleDecision = (decisionId: string) => setExpandedDecisionId((expanded) => (expanded === decisionId ? null : decisionId))
  const openDocument = (target: DocumentTarget) => onOpenItem(target, allCards.find((card) => card.id === target.documentId)?.title ?? "")
  const openPlan = (planId: string) => openDocument({ documentId: planId, tab: OVERVIEW_TAB })
  const isCardShown = (card: OverviewCard) => card.id === selectedId
    || (card.kind === "plan" && card.specifications.some(({ specification }) => specification.id === selectedId))
  const actionsFor = (card: OverviewCard): OverviewActions => ({
    brainstorm,
    run: (action) => cardRuns.run(card.id, action),
    onOpenPlanDetail: (planStore) => openAgentWindow?.(`architect:${planStore}`),
    onOpenDocument: openDocument,
    onShowDecision: showDecision,
  })
  return (
    <div className="flex min-w-0 flex-col">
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
                onOpenPlan={openPlan} />
            </SectionToggle>
          )}
          {/* Empty groups before the first answer would read as "no plans" */}
          {!isLoading && PLAN_GROUPS.map(({ key: group, title }) => {
            const groupSections = sectionsOf(group)
            const cardCount = cardCountOf(groupSections)
            const isOpen = groupOpenOverrides[group] ?? isPlanGroupOpenAtFirst(group, cardCount)
            // Only for what is open: sorting and drawing a card builds its plan's tree
            const sectionCards = (listed: ListedSection) => <>
              {listedCards(listed).map(({ kind, card }) => kind === "fastLane"
                ? <FastLaneCardView key={card.id} card={card} />
                : <OverviewCardView key={card.id} card={card} isShown={isCardShown(card)} refusal={cardRuns.refusalOf(card.id)} onDismissRefusal={() => cardRuns.dismiss(card.id)} actions={actionsFor(card)} />)}
            </>
            return (
              <SectionToggle key={group} title={title} count={cardCount} isOpen={isOpen} onToggle={() => setGroupOpen(group, !isOpen)}>
                {isOpen && (GROUPS_WITH_SECTIONS.has(group)
                  ? groupSections.map((listed) => {
                    const isSectionShown = isSectionOpen(listed.section)
                    return (
                      <div key={listed.section.key}>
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
      {brainstorm.isMissing && <p className="px-2 py-1 text-xs text-ink-faint">This repository has no plans yet.</p>}
      {isLoading && (
        <p className="px-2 py-1 text-xs text-ink-faint">Loading the brainstorm…</p>
      )}
    </div>
  )
}
