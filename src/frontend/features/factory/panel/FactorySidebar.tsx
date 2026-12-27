// The factory panel of a factory session (a Pi session or an agent thread, `features/pi/useThreadFactory`), the first pinned tab of the tab's file panel: tabs Plans (the brainstorm), Analytics
// (./WaveAnalytics) and Docs (./FactoryDocs, what an agent loads of the session repo's map) above one scrolling area.
// - The tab row sits in `FactoryReleaseRow` (./FactoryRelease): tinted, with a promote button, while the factory is behind its master;
//   its status is read only while the Factory tab shows in the open file panel
// - Every tab stays mounted (the others `hidden`), so its state survives a switch; a tab with nothing to show says so in one line.
//   Analytics and Docs mount on their first visit only: their answers are large
// - `error` (a failed panel read or brainstorm open) shows under the tab row, above every tab
// - Each tab's scroll position is saved on the way out and restored on the way back; the open tab is the per-user
//   `factory_panel_tab` setting
// The brainstorm is the flat overview (contract brainstorm-overview): sections in model order, each a list of idea and plan
// cards, and the repo's fast-lane tasks (./fastLaneCards, `useFastLaneTasks`) as cards of Building and Landed; a card or reference opens a document (BrainstormDocument.tsx) in place of the list (contract brainstorm-document),
// with "Back to the list" above it.
// The brainstorm, the fast-lane tasks, the open asks and "Decided for you" are read only while the Plans tab shows in the open
// file panel; the last answers stay in place meanwhile.
// Consumes `useBrainstorm`, `brainstormOverview` and `brainstormDocument`; a plan detail opens its architect's agent window;
// the cards open agents' windows themselves (contract agent-window).
// - Section open state lives here, keyed by section key, so it survives brainstorm refreshes and a visit to a document
// - A section's state is the owner's toggle, else the model's `isOpenAtFirst`
// - The open document target is state mirrored to localStorage `brainstorm-document:<store>`, read once at mount, removed on
//   the way back; once an answer is loaded a target whose card is gone is dropped. The document is keyed by its id only, so a re-read
//   keeps its tab, scroll and drafts. The list's scroll position is saved on the way in and restored on the way back
// - The answer may name ended plans that are not loaded (contract plans-view-slim): lists, counts and filters work without them, and
//   whatever opens one loads it (./UnloadedPlan)
// - A failed edit's message is held per card id (contract brainstorm-owner-actions): each card gets its own `run`, so the actions
//   of the card and its lines report there; it survives refreshes and section moves, and drops once its card leaves the overview
// - Only the read error shows at the brainstorm's top
// - The brainstorm saves and restores the panel's scroll position (`scrollerRef`) on its way to a document and back
// - Above the groups the Decide section (./DecideInbox, model ./decideInbox) lists what needs the owner, each once; it shows
//   while it has items, starts open, and holds which row is expanded so a card's link opens and scrolls to its row
// - The inbox's structured asks (contract decision-asks-api) come from `useOpenAsks`, read only while the Plans tab, its app
//   tab and the page show; an answered one leaves at once. "Decided for you" is read only then too
// - At the Plans panel's end (not inside the brainstorm) "Decided for you" (./DecidedForYou) lists the decisions taken for the
//   owner in the session `origin`, whether or not a brainstorm or inbox items exist: collapsed at first, hidden while it has
//   neither entries nor a read error
// - The list is three collapsible groups with their card counts: Planning (the sections Needs you, Ideas, Parked), Building and
//   Landed (their cards directly). Building starts open, Planning when it has cards, Landed closed; the owner's toggles are
//   stored in localStorage `factory-plans-groups`, read once at mount
// - The Local/Global switch at the tab row's end (device setting `factoryPlanScope`) narrows what the list and the Decide section show
//   to the session's own records and tasks. Global also lists records without an owner. Documents and references reach every card in both.
//   An ask stays listed unless another session asked it: asks of waves and tasks name no session and must not go unseen
// - The Tree/Graph switch beside it (device setting `factoryPlanView`, Graph at first) shows the list or the plan graph
//   (./planGraph, contract work-graph) of the plans in scope; an answer without `work` has neither switch nor graph
//   - The graph loads when it first shows and then stays mounted, hidden, so a document, another tab or Tree keeps its camera and selection
//   - It fills the height the panel has left; the Decide section above it starts closed there
//   - It gets the inbox's items by the node they belong to, and the inbox's own rows to answer them
"use client"

import { Fragment, useCallback, useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type ReactNode, type RefObject } from "react"
import { ArrowLeft, ChevronRight, Factory } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { PillTabs } from "@/components/ui/PillTabs"
import { SidePanelScroll } from "@/components/ui/SidePanel"
import { ROW_SWITCH_CLASSES, ViewSwitch } from "@/components/ui/ViewSwitch"
import { useTabActive } from "@/contexts/TabContext"
import { PinnedPanel, usePanelTabShown } from "@/features/editor/FilePanel"
import { useFactoryRead } from "@/hooks/useFactoryRead"
import { useOpenAsks } from "@/hooks/useOpenAsks"
import { FACTORY_VIEWS } from "@/lib/client"
import type { BrainstormRef } from "@/lib/domain/brainstorm"
import type { WorkGraph, WorkNode } from "agent-factory/answers"
import { readStorage, removeStorage, writeStorage } from "@/lib/storage"
import { useUserSetting } from "@/lib/settings/userSettings"
import { cancelInteraction, interactionPainted, showSurface, startInteraction } from "@/lib/perf"
import { DEVICE_SETTINGS, useDeviceSetting } from "@/lib/settings/deviceSettings"
import { cn, describeError } from "@/lib/utils"
import { FastLaneCardView, OverviewCardView, type OverviewActions } from "./BrainstormCards"
import { BrainstormDocument, type PlanDiscussion } from "./BrainstormDocument"
import { documentOf, OVERVIEW_TAB, type DocumentTarget } from "./brainstormDocument"
import { FactoryDocs } from "./FactoryDocs"
import { FactoryReleaseRow } from "./FactoryRelease"
import { FACTORY_TAB_ID } from "./factoryTab"
import { DecideInbox } from "./DecideInbox"
import { DecidedForYouList, useDecidedForYou } from "./DecidedForYou"
import { decisionItems, decisionsByNode, type DecisionItem } from "./decideInbox"
import { brainstormOverview, emptySection, OVERVIEW_SECTIONS, type OverviewCard, type OverviewSection, type OverviewSectionKey } from "./brainstormOverview"
import { useAgentWindow } from "./agentWindow"
import { fastLaneSections, shownTaskIds, type FastLaneCard, type FastLaneSections } from "./fastLaneCards"
import { LazyPlanGraph } from "./planGraph/LazyPlanGraph"
import type { PlanChanges } from "./planGraph/PlanGraphDetails"
import { useBrainstorm } from "./useBrainstorm"
import { useFastLaneTasks } from "./useFastLaneTasks"
import type { SessionFactory } from "./useSessionWaves"
import { WaveAnalytics } from "./WaveAnalytics"

/** First of the file panel's pinned tabs, before `/btw`. */
const FACTORY_TAB_ORDER = 0
/** localStorage key prefix of the open document, followed by the brainstorm store. */
const DOCUMENT_STORAGE_PREFIX = "brainstorm-document:"
/** localStorage key of the owner's open and closed Plans groups. */
const PLAN_GROUPS_STORAGE_KEY = DEVICE_SETTINGS.factoryPlanGroups.key
const BUTTON_CLASS = "flex items-center gap-1 rounded-md px-2 py-0.5 text-xs text-ink-muted hover:bg-surface-elevated hover:text-ink"
const SECTION_CLASS = "flex w-full min-w-0 items-center gap-1 rounded px-1 py-0.5 text-left text-xs text-ink-muted hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"

/** What the factory panel shows of the session's factory. */
export type FactoryPanelContent = Pick<SessionFactory, "brainstorm" | "waves">

const PANEL_TABS = [
  { value: "plans", label: "Plans" },
  { value: "analytics", label: "Analytics" },
  { value: "docs", label: "Docs" },
] as const

const PLAN_SCOPES = [["local", "Local"], ["global", "Global"]] as const
const PLAN_VIEWS = [["tree", "Tree"], ["graph", "Graph"]] as const
type PlanView = (typeof PLAN_VIEWS)[number][0]

type PanelTab = (typeof PANEL_TABS)[number]["value"]

type PlanGroup = "planning" | "building" | "landed"

/** The Plans groups in display order. */
const PLAN_GROUPS: readonly { key: PlanGroup; title: string }[] = [
  { key: "planning", title: "Planning" },
  { key: "building", title: "Building" },
  { key: "landed", title: "Landed" },
]

/** The group listing each overview section; a new section fails to compile until it has one. */
const GROUP_OF_SECTION: Record<OverviewSectionKey, PlanGroup> = {
  needsYou: "planning", ideas: "planning", parked: "planning", building: "building", landed: "landed",
}

/** A group's sections show as their own collapsible sections inside it; the others' cards show directly. */
const GROUPS_WITH_SECTIONS: ReadonlySet<PlanGroup> = new Set(["planning"])

/** The fast-lane cards each section lists besides the brainstorm's; the others list none. */
const FAST_LANE_SECTIONS: Partial<Record<OverviewSectionKey, keyof FastLaneSections>> = { building: "building", landed: "landed" }

/** A section with the fast-lane cards listed after its brainstorm cards. */
interface ListedSection { section: OverviewSection; fastLaneCards: FastLaneCard[] }

type GroupOpenOverrides = Partial<Record<PlanGroup, boolean>>

/** Whether a group the owner has not toggled shows open: Building always, Planning when it has cards, Landed never. */
function isPlanGroupOpenAtFirst(group: PlanGroup, cardCount: number): boolean {
  if (group === "building") return true
  if (group === "planning") return cardCount > 0
  return false
}

/** The owner's stored group toggles; none when nothing or something unreadable is stored. */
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

/** One entry of a section's list: a brainstorm card or a fast-lane card. */
type ListedCard = { kind: "overview"; card: OverviewCard } | { kind: "fastLane"; card: FastLaneCard }

/** When an entry landed: a plan's last span end, a fast-lane task's merge; null for the rest. */
function landedMsOf(entry: ListedCard): number | null {
  if (entry.kind === "fastLane") return entry.card.landedMs
  return entry.card.kind === "plan" ? entry.card.tree.summary.span?.endedMs ?? null : null
}

/** A section's cards: brainstorm cards, then fast-lane cards; Landed mixes both by landing time, newest first, untimed last. */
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

/**
 * The session's factory as the first tab of the tab's file panel; a new non-null `revealKey` shows it and expands the panel.
 *
 * - Plans: the brainstorm; Analytics: all waves of the machine, or one; Docs: the agents' view of the brainstorm repo's map; each says so
 *   when it has nothing to show
 */
export function FactorySidebar({ factory, origin = null, otherOwnIds = NO_IDS, revealKey = null, error = null, discussion = null }: {
  factory: FactoryPanelContent
  /** The factory session's id: the brainstorm is changed as it, and "Decided for you" lists its factory decisions. */
  origin?: string | null
  /** Further ids the session's records and tasks may carry as their owner. */
  otherOwnIds?: readonly string[]
  revealKey?: string | null
  /** Why the panel is not up to date, shown above the tabs. */
  error?: string | null
  /** The chat beside the panel, which a document's selected text is discussed with. */
  discussion?: PlanDiscussion | null
}) {
  const scroller = useRef<HTMLDivElement>(null)
  const tabIdPrefix = useId()
  const isPanelShown = usePanelTabShown(FACTORY_TAB_ID)
  const [openTab, setOpenTab] = useUserSetting("factory_panel_tab")
  const isPlansShown = isPanelShown && openTab === "plans"
  const [planScope, setPlanScope] = useDeviceSetting(DEVICE_SETTINGS.factoryPlanScope)
  const [planView, setPlanView] = useDeviceSetting(DEVICE_SETTINGS.factoryPlanView)
  const ownIds = useMemo(() => (origin === null ? null : new Set([origin, ...otherOwnIds])), [origin, otherOwnIds])
  // Follows the setting, not the clicks: another mounted panel switches it too
  const [visitedTabs, setVisitedTabs] = useState<ReadonlySet<PanelTab>>(() => new Set([openTab]))
  if (!visitedTabs.has(openTab)) setVisitedTabs(new Set([...visitedTabs, openTab]))
  const scrollTopByTab = useRef<Partial<Record<PanelTab, number>>>({})

  useLayoutEffect(() => {
    if (scroller.current !== null) scroller.current.scrollTop = scrollTopByTab.current[openTab] ?? 0
  }, [openTab])

  const switchTab = (tab: PanelTab) => {
    if (tab !== "plans") cancelInteraction("open_plans")
    else if (openTab !== "plans" && brainstorm) startInteraction("open_plans")
    scrollTopByTab.current[openTab] = scroller.current?.scrollTop ?? 0
    setOpenTab(tab)
  }
  const panelProps = (tab: PanelTab) => ({ tab, idPrefix: tabIdPrefix, isOpen: tab === openTab })
  const { brainstorm, waves } = factory
  // The answer FactoryBrainstorm keeps current; hidden, this reader starts no read of its own
  const { answer: brainstormAnswer } = useFactoryRead(brainstorm && FACTORY_VIEWS.plansPanel.brainstorm(brainstorm.repo), { isShown: false })
  const hasPlanGraph = brainstormAnswer?.work !== undefined
  return (
    <PinnedPanel id={FACTORY_TAB_ID} label="Factory" icon={Factory} order={FACTORY_TAB_ORDER} revealKey={revealKey}>
      <FactoryReleaseRow isShown={isPanelShown}>
        <PillTabs options={PANEL_TABS} value={openTab} onChange={switchTab} className="font-sans"
          tabs={{ label: "Factory views", idPrefix: tabIdPrefix, panelId: panelIdOf(tabIdPrefix) }} />
        {openTab === "plans" && brainstorm && (
          <div className="ml-auto flex min-w-0 flex-wrap justify-end gap-1">
            {hasPlanGraph && <ViewSwitch label="Show plans as" value={planView} onChange={setPlanView} options={PLAN_VIEWS} {...ROW_SWITCH_CLASSES} />}
            {ownIds !== null && <ViewSwitch label="Plans of" value={planScope} onChange={setPlanScope} options={PLAN_SCOPES} {...ROW_SWITCH_CLASSES} />}
          </div>
        )}
      </FactoryReleaseRow>
      {error && <ErrorText className="px-3 py-1">Factory panel not updated: {error}</ErrorText>}
      {/* A grid stretches its content to the panel's height, which the plan graph fills */}
      <SidePanelScroll className="grid grid-cols-[minmax(0,1fr)] px-2 py-2" scrollerRef={scroller}>
        <FactoryTabPanel {...panelProps("plans")}>
          {brainstorm
            // Keyed by store so the open document never carries over to another brainstorm.
            ? <FactoryBrainstorm key={brainstorm.store} brainstormRef={brainstorm} origin={origin} scrollerRef={scroller}
              shownOwnerIds={planScope === "local" ? ownIds : null} view={planView} isShown={isPlansShown} discussion={discussion} />
            : <EmptyTabNote>This session has no brainstorm.</EmptyTabNote>}
          <DecidedForYouSection origin={origin} isShown={isPlansShown} />
        </FactoryTabPanel>
        <FactoryTabPanel {...panelProps("analytics")}>
          {visitedTabs.has("analytics") && <WaveAnalytics waves={waves.map(({ id, tag }) => ({ id, tag }))} />}
        </FactoryTabPanel>
        <FactoryTabPanel {...panelProps("docs")}>
          {brainstorm
            ? visitedTabs.has("docs") && <FactoryDocs key={brainstorm.repo} repo={brainstorm.repo} />
            : <EmptyTabNote>This session has no brainstorm, so no repository to show the map of.</EmptyTabNote>}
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
      className={cn("min-h-full min-w-0 flex-col gap-3", isOpen ? "flex" : "hidden")}>
      {children}
    </div>
  )
}

function EmptyTabNote({ children }: { children: ReactNode }) {
  return <p className="px-2 py-1 font-sans text-xs text-ink-faint">{children}</p>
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

const NO_IDS: readonly string[] = []

/** The "Decided for you" section below the Plans panel's content: hidden without entries or a read error, closed at first. */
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

/** Whether one of the sessions `ownerIds` owns the card's record; a record older than the owner field has none. */
const isOwnedBy = (card: OverviewCard, ownerIds: ReadonlySet<string>): boolean =>
  ((card.kind === "idea" ? card.idea : card.plan).sessions ?? []).some((session) => ownerIds.has(session))

/** The ids of the listed plans `ownerIds` own (null: of all); the same set until its content changes, as the graph lays out anew for another. */
function useShownPlanIds(cards: readonly OverviewCard[], ownerIds: ReadonlySet<string> | null): ReadonlySet<string> {
  const shownPlans = cards.filter((card) => card.kind === "plan" && (ownerIds === null || isOwnedBy(card, ownerIds)))
  const idsAsText = JSON.stringify(shownPlans.map((card) => card.id))
  return useMemo(() => new Set(JSON.parse(idsAsText) as string[]), [idsAsText])
}

/** The inbox's `decisions` by their node of `work`; the same map until its content changes, as the graph computes all facts anew for another. */
function useDecisionsByNodeId(
  decisions: readonly DecisionItem[], cards: readonly OverviewCard[], work: WorkGraph | undefined,
): ReadonlyMap<string, readonly DecisionItem[]> {
  const entriesAsText = useMemo(
    () => JSON.stringify(work === undefined ? [] : [...decisionsByNode(decisions, cards, work)]), [decisions, cards, work],
  )
  return useMemo(() => new Map(JSON.parse(entriesAsText) as [string, DecisionItem[]][]), [entriesAsText])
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

/** Tell the performance records that the plans are in front, and end `open_plans` once they are drawn. */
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

/**
 * The read error, the Decide inbox and the brainstorm's groups of cards or plan graph, or the open document with the way back in their place.
 * `scrollerRef` is the panel's scrolling element, whose position the way to a document and back saves and restores.
 */
export function FactoryBrainstorm({ brainstormRef, origin, scrollerRef, shownOwnerIds = null, view = "tree", isShown = true, discussion = null }: {
  brainstormRef: BrainstormRef
  /** The session the owner's changes are made from. */
  origin: string | null
  scrollerRef: RefObject<HTMLDivElement | null>
  /** The list and the graph show only what these sessions own; null: everything. */
  shownOwnerIds?: ReadonlySet<string> | null
  /** `graph` falls back to the list while the answer has no `work`. */
  view?: PlanView
  /** False while mounted but hidden: the brainstorm, the fast-lane tasks and the open asks are then not read. */
  isShown?: boolean
  discussion?: PlanDiscussion | null
}) {
  const openAgentWindow = useAgentWindow()
  const brainstorm = useBrainstorm(brainstormRef, origin, isShown)
  const storageKey = `${DOCUMENT_STORAGE_PREFIX}${brainstormRef.store}`
  const [refusalsByCardId, setRefusalsByCardId] = useState<Readonly<Record<string, string>>>({})
  const [sectionOpenOverrides, setSectionOpenOverrides] = useState<Partial<Record<OverviewSectionKey, boolean>>>({})
  const [openTarget, setOpenTarget] = useState<DocumentTarget | null>(() => readStoredTarget(storageKey))
  const [groupOpenOverrides, setGroupOpenOverrides] = useState<GroupOpenOverrides>(readStoredGroupOverrides)
  const [decideOpenOverrides, setDecideOpenOverrides] = useState<Partial<Record<PlanView, boolean>>>({})
  const [isGraphVisited, setIsGraphVisited] = useState(false)
  const [expandedDecisionId, setExpandedDecisionId] = useState<string | null>(null)
  const listScrollTop = useRef(0)
  const pendingScrollTop = useRef<number | null>(null)
  const pendingRevealDecisionId = useRef<string | null>(null)
  const answer = brainstorm.brainstorm
  const sections = useMemo(() => (answer === null ? [] : brainstormOverview(answer)), [answer])
  const { tasks: fastLaneTasks, readAtMs } = useFastLaneTasks(brainstormRef.repo, isShown)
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
  const shownPlanIds = useShownPlanIds(allCards, shownOwnerIds)
  const isTabActive = useTabActive()
  const [isGraphDrawn, setIsGraphDrawn] = useState(false)
  const markGraphDrawn = useCallback(() => setIsGraphDrawn(true), [])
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
  const work = answer?.work
  const { loadPlan } = brainstorm
  const settledPlans = answer?.settledPlans
  const unloadedPlans = useMemo(() => (settledPlans === undefined ? null : { settledById: settledPlans, loadPlan }), [settledPlans, loadPlan])
  const decisionsByNodeId = useDecisionsByNodeId(decisions, allCards, work)
  const shownView: PlanView = work === undefined ? "tree" : view
  const isGraphShown = shownView === "graph" && openDocument === null
  if (isGraphShown && isShown && !isGraphVisited) setIsGraphVisited(true)
  usePlansRecords({
    isInFront: isShown && isTabActive,
    entryCount: answer === null ? undefined : cardCountOf(listedSections),
    isDrawn: !isGraphShown || isGraphDrawn,
    hasFailed: brainstorm.readError !== null,
  })
  const isDecideOpen = decideOpenOverrides[shownView] ?? shownView === "tree"
  const setIsDecideOpen = useCallback((isOpen: boolean) =>
    setDecideOpenOverrides((overrides) => ({ ...overrides, [shownView]: isOpen })), [shownView])

  useEffect(() => writeStorage(PLAN_GROUPS_STORAGE_KEY, JSON.stringify(groupOpenOverrides)), [groupOpenOverrides])
  useEffect(() => {
    if (openTarget === null) removeStorage(storageKey)
    else writeStorage(storageKey, JSON.stringify(openTarget))
  }, [openTarget, storageKey])

  useLayoutEffect(() => {
    const decisionId = pendingRevealDecisionId.current
    if (decisionId === null) return
    pendingRevealDecisionId.current = null
    scrollerRef.current?.querySelector(`[data-decision-id="${decisionId}"]`)?.scrollIntoView?.({ block: "nearest" })
  })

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
      setRefusal(cardId, describeError(failure))
      return false
    }
  }, [setRefusal])
  const isSectionOpen = (section: OverviewSection) => sectionOpenOverrides[section.key] ?? section.isOpenAtFirst
  const setSectionOpen = (key: OverviewSectionKey, isOpen: boolean) =>
    setSectionOpenOverrides((overrides) => ({ ...overrides, [key]: isOpen }))
  const isListShown = openDocument === null
  const sectionsOf = (group: PlanGroup) => listedSections.filter(({ section }) => GROUP_OF_SECTION[section.key] === group)
  const setGroupOpen = (group: PlanGroup, isOpen: boolean) =>
    setGroupOpenOverrides((overrides) => ({ ...overrides, [group]: isOpen }))
  const openTargetDocument = useCallback((target: DocumentTarget) => {
    if (isListShown) listScrollTop.current = scrollerRef.current?.scrollTop ?? 0
    const isOtherDocument = target.documentId !== openTarget?.documentId
    if (isOtherDocument) pendingScrollTop.current = 0
    setOpenTarget(target)
  }, [isListShown, openTarget, scrollerRef])
  const showDecision = useCallback((decisionId: string) => {
    pendingRevealDecisionId.current = decisionId
    setIsDecideOpen(true)
    setExpandedDecisionId(decisionId)
  }, [setIsDecideOpen])
  const toggleDecision = (decisionId: string) => setExpandedDecisionId((expanded) => (expanded === decisionId ? null : decisionId))
  const openPlan = (planId: string) => openTargetDocument({ documentId: planId, tab: OVERVIEW_TAB })
  const renderDecisions = (items: readonly DecisionItem[]) => (
    <DecideInbox items={items} brainstorm={brainstorm} expandedId={expandedDecisionId} onToggle={toggleDecision}
      onOpenPlan={openPlan} onAskAnswered={markAnswered} />
  )
  const backToList = () => {
    pendingScrollTop.current = listScrollTop.current
    setOpenTarget(null)
  }
  const changePlan = async (planId: string, changes: PlanChanges) => {
    const plan = answer?.logs.plan.items.find((item) => item.id === planId)
    if (plan === undefined) throw new Error(`The brainstorm no longer has the plan ${planId}`)
    await brainstorm.edit("plan", plan, changes)
  }
  const detailsOpenerOf = ({ kind, id }: WorkNode): (() => void) | null => {
    if (kind === "plan") return () => openPlan(id)
    if (openAgentWindow === null) return null
    if (kind === "wave") return () => openAgentWindow(`orchestrator:${id}`)
    const isTaskStarted = Boolean(answer?.graph.nodes.find((node) => node.id === id)?.span)
    return isTaskStarted ? () => openAgentWindow(`coder:${id}`) : null
  }
  const actionsFor = (card: OverviewCard): OverviewActions => ({
    brainstorm,
    run: (action) => runForCard(card.id, action),
    onOpenPlanDetail: (planStore) => openAgentWindow?.(`architect:${planStore}`),
    onOpenDocument: openTargetDocument,
    onShowDecision: showDecision,
  })
  return (
    <div className={cn("flex min-w-0 flex-col", isGraphShown && "grow")}>
      {brainstorm.readError !== null && (
        <ErrorText className="whitespace-pre-wrap break-words px-2 py-1">
          The brainstorm could not be read: {brainstorm.readError}
        </ErrorText>
      )}
      {openDocument !== null && (
        <div className="flex items-center gap-1 py-1">
          <button type="button" className={BUTTON_CLASS} onClick={backToList}>
            <ArrowLeft aria-hidden className="h-3 w-3" />Back to the {shownView === "graph" ? "graph" : "list"}
          </button>
        </div>
      )}
      {openTarget !== null && openDocument !== null && (
        <BrainstormDocument key={openTarget.documentId} document={openDocument} tab={openTarget.tab}
          onSelectTab={(tab) => setOpenTarget({ ...openTarget, tab })} refusal={refusalsByCardId[openTarget.documentId] ?? null}
          onDismissRefusal={() => setRefusal(openTarget.documentId, null)} actions={actionsFor(openDocument.card)} discussion={discussion} isShown={isShown} />
      )}
      {isListShown && (
        <div className="flex min-w-0 flex-col gap-3 pt-1">
          {decisions.length > 0 && (
            <SectionToggle title="Decide" count={decisions.length} isOpen={isDecideOpen} onToggle={() => setIsDecideOpen(!isDecideOpen)}>
              {renderDecisions(decisions)}
            </SectionToggle>
          )}
          {shownView === "tree" && PLAN_GROUPS.map(({ key: group, title }) => {
            const groupSections = sectionsOf(group)
            const cardCount = cardCountOf(groupSections)
            const isOpen = groupOpenOverrides[group] ?? isPlanGroupOpenAtFirst(group, cardCount)
            // Only for what is open: sorting and drawing a card builds its plan's tree
            const sectionCards = (listed: ListedSection) => <>
              {listedCards(listed).map(({ kind, card }) => kind === "fastLane"
                ? <FastLaneCardView key={card.id} card={card} />
                : <OverviewCardView key={card.id} card={card} refusal={refusalsByCardId[card.id] ?? null}
                  onDismissRefusal={() => setRefusal(card.id, null)} actions={actionsFor(card)} />)}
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
      )}
      {work !== undefined && isGraphVisited && (
        // The surface needs a definite height, which a box grown inside a scrolling column only gives to positioned content.
        // It reaches over the panel's padding to its edges
        <div hidden={!isGraphShown} className={cn("relative -mx-2 -mb-3 mt-1 min-h-96 grow", !isGraphShown && "hidden")}>
          <div className="absolute inset-0">
            <LazyPlanGraph work={work} graphNodes={answer?.graph.nodes ?? []} shownPlanIds={shownPlanIds} changePlan={changePlan} detailsOpenerOf={detailsOpenerOf}
              decisionsByNodeId={decisionsByNodeId} renderDecisions={renderDecisions} unloadedPlans={unloadedPlans} onDrawn={markGraphDrawn} />
          </div>
        </div>
      )}
      {brainstorm.readError === null && isListShown && answer === null && (
        <p className="px-2 py-1 text-xs text-ink-faint">Loading the brainstorm…</p>
      )}
    </div>
  )
}
