// The factory panel of a factory Pi session, the first pinned tab of the tab's file panel: tabs Plans (the brainstorm) and Analytics
// (./WaveAnalytics) above one scrolling area.
// - The tab row sits in `FactoryReleaseRow` (./FactoryRelease): tinted, with a promote button, while the factory is behind its master
// - Every tab stays mounted (the others `hidden`), so its state survives a switch; a tab with nothing to show says so in one line
// - Each tab's scroll position is saved on the way out and restored on the way back; the open tab is stored in localStorage
//   `factory-panel-tab`, read once at mount
// The brainstorm is the flat overview (contract brainstorm-overview): sections in model order, each a list of idea and plan
// cards, and the repo's fast-lane tasks (./fastLaneCards, `useFastLaneTasks`) as cards of Building and Landed; a card or reference opens a document (BrainstormDocument.tsx) in place of the list (contract brainstorm-document),
// with "Back to the list" above it.
// Consumes `useBrainstorm`, `brainstormOverview` and `brainstormDocument`; a plan detail opens its architect's agent window,
// the Docs button the .docs context; the cards open agents' windows themselves (contract agent-window).
// - Section open state lives here, keyed by section key, so it survives brainstorm refreshes and a visit to a document
// - A section's state is the owner's toggle, else the model's `isOpenAtFirst`
// - The open document target is state mirrored to localStorage `brainstorm-document:<store>`, read once at mount, removed on
//   the way back; once an answer is loaded a target whose card is gone is dropped. The document is keyed by its id only, so a re-read
//   keeps its tab, scroll and drafts. The list's scroll position is saved on the way in and restored on the way back
// - A failed edit's message is held per card id (contract brainstorm-owner-actions): each card gets its own `run`, so the actions
//   of the card and its lines report there; it survives refreshes and section moves, and drops once its card leaves the overview
// - Only the read error shows at the brainstorm's top
// - The brainstorm saves and restores the panel's scroll position (`scrollerRef`) on its way to a document and back
// - Three combinable filter toggles above the list (planning: Needs you, Ideas, Parked; building; landed) hide their sections
//   without touching section order or open state; all start on, and the choice is stored in localStorage `factory-plans-filter`
//   (the shown values, comma-separated), read once at mount. They live here, outside the plan card (./BrainstormCards)
"use client"

import { useCallback, useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type ReactNode, type RefObject } from "react"
import { ArrowLeft, BookOpen, ChevronRight, Factory } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { PillTabs } from "@/components/ui/PillTabs"
import { SidePanelScroll } from "@/components/ui/SidePanel"
import { PinnedPanel } from "@/features/editor/FilePanel"
import type { BrainstormRef } from "@/lib/domain/brainstorm"
import { ApiError } from "@/lib/backend/api"
import { readStorage, removeStorage, writeStorage } from "@/lib/storage"
import { cn } from "@/lib/utils"
import type { OpenContext } from "./agentContext"
import { FastLaneCardView, OverviewCardView, type OverviewActions } from "./BrainstormCards"
import { BrainstormDocument } from "./BrainstormDocument"
import { documentOf, type DocumentTarget } from "./brainstormDocument"
import { FactoryReleaseRow } from "./FactoryRelease"
import { brainstormOverview, emptySection, OVERVIEW_SECTIONS, type OverviewCard, type OverviewSection, type OverviewSectionKey } from "./brainstormOverview"
import { useAgentWindow } from "./agentWindow"
import { fastLaneSections, shownTaskIds, type FastLaneCard, type FastLaneSections } from "./fastLaneCards"
import { useBrainstorm } from "./useBrainstorm"
import { useFastLaneTasks } from "./useFastLaneTasks"
import type { SessionFactory } from "./useSessionWaves"
import { WaveAnalytics } from "./WaveAnalytics"

/** First of the file panel's pinned tabs, before `/btw`. */
const FACTORY_TAB_ORDER = 0
/** localStorage key prefix of the open document, followed by the brainstorm store. */
const DOCUMENT_STORAGE_PREFIX = "brainstorm-document:"
/** localStorage key of the panel's last open tab. */
const PANEL_TAB_STORAGE_KEY = "factory-panel-tab"
/** localStorage key of the Plans filter's shown values. */
const PLANS_FILTER_STORAGE_KEY = "factory-plans-filter"
const BUTTON_CLASS = "flex items-center gap-1 rounded-md px-2 py-0.5 text-xs text-ink-muted hover:bg-surface-elevated hover:text-ink"
const SECTION_CLASS = "flex w-full min-w-0 items-center gap-1 rounded px-1 py-0.5 text-left text-xs text-ink-muted hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"

/** What the factory panel shows of the session's factory. */
export type FactoryPanelContent = Pick<SessionFactory, "brainstorm" | "waves">

const PANEL_TABS = [
  { value: "plans", label: "Plans" },
  { value: "analytics", label: "Analytics" },
] as const

type PanelTab = (typeof PANEL_TABS)[number]["value"]

function readStoredPanelTab(): PanelTab {
  const stored = readStorage(PANEL_TAB_STORAGE_KEY)
  return PANEL_TABS.find((tab) => tab.value === stored)?.value ?? "plans"
}

type PlanFilter = "planning" | "building" | "landed"

/** The Plans filter's values in display order. */
const PLAN_FILTERS: readonly { value: PlanFilter; label: string }[] = [
  { value: "planning", label: "Planning" },
  { value: "building", label: "Building" },
  { value: "landed", label: "Landed" },
]

/** The filter showing each overview section; a new section fails to compile until it has one. */
const FILTER_OF_SECTION: Record<OverviewSectionKey, PlanFilter> = {
  needsYou: "planning", ideas: "planning", parked: "planning", building: "building", landed: "landed",
}

/** The fast-lane cards each section lists besides the brainstorm's; the others list none. */
const FAST_LANE_SECTIONS: Partial<Record<OverviewSectionKey, keyof FastLaneSections>> = { building: "building", landed: "landed" }

/** A section with the fast-lane cards listed after its brainstorm cards. */
interface ListedSection { section: OverviewSection; fastLaneCards: FastLaneCard[] }

const ALL_PLAN_FILTERS: readonly PlanFilter[] = PLAN_FILTERS.map((filter) => filter.value)

/** The stored shown filter values; all of them when nothing is stored. */
function readStoredPlanFilters(): ReadonlySet<PlanFilter> {
  const stored = readStorage(PLANS_FILTER_STORAGE_KEY)
  if (stored === null) return new Set(ALL_PLAN_FILTERS)
  const storedValues = stored.split(",")
  return new Set(ALL_PLAN_FILTERS.filter((value) => storedValues.includes(value)))
}

/**
 * The session's factory as the first tab of the tab's file panel; a new non-null `revealKey` shows it and expands the panel.
 *
 * - Plans: the brainstorm; Analytics: the session's waves; each says so when it has nothing to show
 */
export function FactorySidebar({ factory, revealKey = null, onOpenContext }: {
  factory: FactoryPanelContent
  revealKey?: string | null
  onOpenContext: OpenContext
}) {
  const scroller = useRef<HTMLDivElement>(null)
  const tabIdPrefix = useId()
  const [openTab, setOpenTab] = useState<PanelTab>(readStoredPanelTab)
  const scrollTopByTab = useRef<Partial<Record<PanelTab, number>>>({})

  useEffect(() => writeStorage(PANEL_TAB_STORAGE_KEY, openTab), [openTab])
  useLayoutEffect(() => {
    if (scroller.current !== null) scroller.current.scrollTop = scrollTopByTab.current[openTab] ?? 0
  }, [openTab])

  const switchTab = (tab: PanelTab) => {
    scrollTopByTab.current[openTab] = scroller.current?.scrollTop ?? 0
    setOpenTab(tab)
  }
  const panelProps = (tab: PanelTab) => ({ tab, idPrefix: tabIdPrefix, isOpen: tab === openTab })
  const { brainstorm, waves } = factory
  return (
    <PinnedPanel id="factory" label="Factory" icon={Factory} order={FACTORY_TAB_ORDER} revealKey={revealKey}>
      <FactoryReleaseRow>
        <PillTabs options={PANEL_TABS} value={openTab} onChange={switchTab} className="font-sans"
          tabs={{ label: "Factory views", idPrefix: tabIdPrefix, panelId: panelIdOf(tabIdPrefix) }} />
      </FactoryReleaseRow>
      <SidePanelScroll className="px-2 pb-3" scrollerRef={scroller}>
        <FactoryTabPanel {...panelProps("plans")}>
          {brainstorm
            // Keyed by store so the open document never carries over to another brainstorm.
            ? <FactoryBrainstorm key={brainstorm.store} brainstormRef={brainstorm} onOpenContext={onOpenContext} scrollerRef={scroller} />
            : <EmptyTabNote>This session has no brainstorm.</EmptyTabNote>}
        </FactoryTabPanel>
        <FactoryTabPanel {...panelProps("analytics")}>
          {waves.length > 0
            ? <WaveAnalytics waves={waves.map(({ id, tag }) => ({ id, tag }))} />
            : <EmptyTabNote>This session has no waves yet.</EmptyTabNote>}
        </FactoryTabPanel>
      </SidePanelScroll>
    </PinnedPanel>
  )
}

const panelIdOf = (idPrefix: string) => `${idPrefix}-panel`

/** One tab's content; only the open tab's panel carries the id its tab points to, the others stay mounted but hidden. */
function FactoryTabPanel({ tab, idPrefix, isOpen, children }: { tab: PanelTab; idPrefix: string; isOpen: boolean; children: ReactNode }) {
  return (
    <div role="tabpanel" id={isOpen ? panelIdOf(idPrefix) : undefined} aria-labelledby={`${idPrefix}-${tab}`} hidden={!isOpen}
      className={cn("min-w-0 flex-col gap-3", isOpen ? "flex" : "hidden")}>
      {children}
    </div>
  )
}

function EmptyTabNote({ children }: { children: ReactNode }) {
  return <p className="px-2 py-1 font-sans text-xs text-ink-faint">{children}</p>
}

function errorMessage(error: unknown): string {
  return error instanceof ApiError || error instanceof Error ? error.message : String(error)
}

/** A section's title row, with its count when given, opening and closing its content. */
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
        <span className="font-medium text-ink">{title}</span>
        {count !== undefined && <span className="tabular-nums text-ink-faint">{count}</span>}
      </button>
      {isOpen && children}
    </section>
  )
}

/** The Plans filter: one pressed-state toggle per value, each with its count of cards. */
function PlanFilterToggles({ shown, countOf, onToggle }: {
  shown: ReadonlySet<PlanFilter>
  countOf: (filter: PlanFilter) => number
  onToggle: (filter: PlanFilter) => void
}) {
  return (
    <div role="group" aria-label="Plans filter" className="flex flex-wrap gap-1 pb-2">
      {PLAN_FILTERS.map(({ value, label }) => {
        const isShown = shown.has(value)
        return (
          <button key={value} type="button" aria-pressed={isShown} onClick={() => onToggle(value)}
            className={cn("flex items-center gap-1.5 rounded-full border px-2 py-0.5 font-sans text-[10px] transition-colors",
              "focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted",
              isShown ? "border-ink-muted text-ink" : "border-divider text-ink-faint hover:text-ink-muted")}>
            <span>{label}</span>
            <span className="font-mono tabular-nums">{countOf(value)}</span>
          </button>
        )
      })}
    </div>
  )
}

/** The stored open document of the brainstorm store's panel; null when none or unreadable. */
function readStoredTarget(storageKey: string): DocumentTarget | null {
  const stored = readStorage(storageKey)
  if (stored === null) return null
  try {
    const parsed: unknown = JSON.parse(stored)
    const isTarget = typeof parsed === "object" && parsed !== null
      && typeof (parsed as DocumentTarget).documentId === "string" && typeof (parsed as DocumentTarget).tab === "string"
    return isTarget ? { documentId: (parsed as DocumentTarget).documentId, tab: (parsed as DocumentTarget).tab } : null
  } catch {
    return null
  }
}

/**
 * The read error, the Docs row, and the brainstorm's sections of cards, or the open document in their place.
 * `scrollerRef` is the panel's scrolling element, whose position the way to a document and back saves and restores.
 */
export function FactoryBrainstorm({ brainstormRef, onOpenContext, scrollerRef }: {
  brainstormRef: BrainstormRef
  onOpenContext: OpenContext
  scrollerRef: RefObject<HTMLDivElement | null>
}) {
  const openAgentWindow = useAgentWindow()
  const brainstorm = useBrainstorm(brainstormRef)
  const storageKey = `${DOCUMENT_STORAGE_PREFIX}${brainstormRef.store}`
  const [refusalsByCardId, setRefusalsByCardId] = useState<Readonly<Record<string, string>>>({})
  const [sectionOpenOverrides, setSectionOpenOverrides] = useState<Partial<Record<OverviewSectionKey, boolean>>>({})
  const [openTarget, setOpenTarget] = useState<DocumentTarget | null>(() => readStoredTarget(storageKey))
  const [shownFilters, setShownFilters] = useState<ReadonlySet<PlanFilter>>(readStoredPlanFilters)
  const listScrollTop = useRef(0)
  const pendingScrollTop = useRef<number | null>(null)
  const answer = brainstorm.brainstorm
  const sections = useMemo(() => (answer === null ? [] : brainstormOverview(answer)), [answer])
  const { tasks: fastLaneTasks, readAtMs } = useFastLaneTasks(brainstormRef.repo)
  const allCards = useMemo(() => sections.flatMap((section) => section.cards), [sections])
  const fastLane = useMemo(
    () => fastLaneSections(fastLaneTasks, readAtMs, shownTaskIds(allCards)), [fastLaneTasks, readAtMs, allCards],
  )
  const listedSections = useMemo(() => OVERVIEW_SECTIONS.flatMap((key): ListedSection[] => {
    const section = sections.find((candidate) => candidate.key === key) ?? emptySection(key)
    const fastLaneKey = FAST_LANE_SECTIONS[key]
    const fastLaneCards = fastLaneKey === undefined ? [] : fastLane[fastLaneKey]
    return section.cards.length + fastLaneCards.length > 0 ? [{ section, fastLaneCards }] : []
  }), [sections, fastLane])
  const openDocument = openTarget === null ? null : documentOf(sections, openTarget.documentId)
  const isOpenTargetGone = answer !== null && openTarget !== null && openDocument === null
  const [prunedForSections, setPrunedForSections] = useState(sections)
  if (answer !== null && prunedForSections !== sections) {
    // Adjusting state during render, not in an effect, so a message never paints for a card already gone.
    setPrunedForSections(sections)
    const cardIds = new Set(sections.flatMap((section) => section.cards.map((card) => card.id)))
    const kept = Object.entries(refusalsByCardId).filter(([cardId]) => cardIds.has(cardId))
    if (kept.length !== Object.keys(refusalsByCardId).length) setRefusalsByCardId(Object.fromEntries(kept))
  }
  if (isOpenTargetGone) setOpenTarget(null)

  useEffect(() => writeStorage(PLANS_FILTER_STORAGE_KEY, [...shownFilters].join(",")), [shownFilters])
  useEffect(() => {
    if (openTarget === null) removeStorage(storageKey)
    else writeStorage(storageKey, JSON.stringify(openTarget))
  }, [openTarget, storageKey])

  useLayoutEffect(() => {
    const scrollTop = pendingScrollTop.current
    if (scrollTop === null || scrollerRef.current === null) return
    pendingScrollTop.current = null
    scrollerRef.current.scrollTop = scrollTop
  })

  const setRefusal = useCallback((cardId: string, refusal: string | null) => setRefusalsByCardId((refusals) => {
    if (refusal !== null) return { ...refusals, [cardId]: refusal }
    if (!(cardId in refusals)) return refusals
    const remaining = { ...refusals }
    delete remaining[cardId]
    return remaining
  }), [])
  const runForCard = useCallback(async (cardId: string, action: () => Promise<unknown>) => {
    try {
      await action()
      setRefusal(cardId, null)
      return true
    } catch (failure) {
      setRefusal(cardId, errorMessage(failure))
      return false
    }
  }, [setRefusal])
  const isSectionOpen = (section: OverviewSection) => sectionOpenOverrides[section.key] ?? section.isOpenAtFirst
  const setSectionOpen = (key: OverviewSectionKey, isOpen: boolean) =>
    setSectionOpenOverrides((overrides) => ({ ...overrides, [key]: isOpen }))
  const isListShown = openDocument === null
  const shownSections = listedSections.filter(({ section }) => shownFilters.has(FILTER_OF_SECTION[section.key]))
  const cardCountOf = (filter: PlanFilter) => listedSections
    .filter(({ section }) => FILTER_OF_SECTION[section.key] === filter)
    .reduce((count, { section, fastLaneCards }) => count + section.cards.length + fastLaneCards.length, 0)
  const toggleFilter = (filter: PlanFilter) => setShownFilters((shown) => {
    const toggled = new Set(shown)
    if (toggled.has(filter)) toggled.delete(filter)
    else toggled.add(filter)
    return toggled
  })
  const openTargetDocument = useCallback((target: DocumentTarget) => {
    if (isListShown) listScrollTop.current = scrollerRef.current?.scrollTop ?? 0
    const isOtherDocument = target.documentId !== openTarget?.documentId
    if (isOtherDocument) pendingScrollTop.current = 0
    setOpenTarget(target)
  }, [isListShown, openTarget, scrollerRef])
  const backToList = () => {
    pendingScrollTop.current = listScrollTop.current
    setOpenTarget(null)
  }
  const actionsFor = (card: OverviewCard): OverviewActions => ({
    brainstorm,
    run: (action) => runForCard(card.id, action),
    onOpenPlanDetail: (planStore) => openAgentWindow?.(`architect:${planStore}`),
    onOpenDocument: openTargetDocument,
  })
  return (
    <div className="flex min-w-0 flex-col">
      {brainstorm.readError !== null && (
        <ErrorText className="whitespace-pre-wrap break-words px-2 py-1">
          The brainstorm could not be read: {brainstorm.readError}
        </ErrorText>
      )}
      <div className="flex items-center gap-1 py-1">
        {openDocument !== null && (
          <button type="button" className={BUTTON_CLASS} onClick={backToList}>
            <ArrowLeft aria-hidden className="h-3 w-3" />Back to the list
          </button>
        )}
        <button type="button" className={BUTTON_CLASS} onClick={() => onOpenContext({ kind: "docs", repo: brainstormRef.repo })}>
          <BookOpen aria-hidden className="h-3 w-3" />Docs
        </button>
      </div>
      {openTarget !== null && openDocument !== null && (
        <BrainstormDocument key={openTarget.documentId} document={openDocument} tab={openTarget.tab}
          onSelectTab={(tab) => setOpenTarget({ ...openTarget, tab })} refusal={refusalsByCardId[openTarget.documentId] ?? null}
          onDismissRefusal={() => setRefusal(openTarget.documentId, null)} actions={actionsFor(openDocument.card)} />
      )}
      {isListShown && <PlanFilterToggles shown={shownFilters} countOf={cardCountOf} onToggle={toggleFilter} />}
      {isListShown && (
        <div className="flex min-w-0 flex-col gap-3">
          {shownSections.map(({ section, fastLaneCards }) => {
            const isOpen = isSectionOpen(section)
            return (
              <SectionToggle key={section.key} title={section.title} count={section.cards.length + fastLaneCards.length} isOpen={isOpen} onToggle={() => setSectionOpen(section.key, !isOpen)}>
                {section.cards.map((card) => (
                  <OverviewCardView key={card.id} card={card} refusal={refusalsByCardId[card.id] ?? null}
                    onDismissRefusal={() => setRefusal(card.id, null)} actions={actionsFor(card)} />
                ))}
                {fastLaneCards.map((card) => <FastLaneCardView key={card.id} card={card} />)}
              </SectionToggle>
            )
          })}
        </div>
      )}
      {brainstorm.readError === null && isListShown && (
        <BrainstormPlaceholder isLoading={answer === null} hasCards={shownSections.length > 0} />
      )}
    </div>
  )
}

/** What the tab says instead of an empty view: still loading, or no card to show. */
function BrainstormPlaceholder({ isLoading, hasCards }: { isLoading: boolean; hasCards: boolean }) {
  if (isLoading) return <p className="px-2 py-1 text-xs text-ink-faint">Loading the brainstorm…</p>
  if (hasCards) return null
  return <p className="px-2 py-1 text-xs text-ink-faint">No cards to show.</p>
}
