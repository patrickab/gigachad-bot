// The brainstorm of a factory Pi session as the flat overview (contract brainstorm-overview), the pinned tab of the tab's file panel.
// Sections in model order, each a list of idea and plan cards; a card or reference opens a document (BrainstormDocument.tsx) in
// place of the list (contract brainstorm-document), with "Back to the list" above it.
// Consumes `useBrainstorm`, `brainstormOverview` and `brainstormDocument`; opens tasks, a specification's plan detail
// (FactoryDetailWindow) and the .docs context.
// - Section open state lives here, keyed by section key, so it survives brainstorm refreshes and a visit to a document
// - A section's state is the owner's toggle, else the model's `isOpenAtFirst`
// - The open document target is state mirrored to localStorage `brainstorm-document:<store>`, read once at mount, removed on
//   the way back; once an answer is loaded a target whose card is gone is dropped. The document is keyed by its id only, so a re-read
//   keeps its tab, scroll and drafts. The list's scroll position is saved on the way in and restored on the way back
// - A failed edit's message is held per card id (contract brainstorm-owner-actions): each card gets its own `run`, so the actions
//   of the card and its lines report there; it survives refreshes and section moves, and drops once its card leaves the overview
// - Only the read error shows at the panel top
// - Props stay as PiTab and its tests use them
"use client"

import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react"
import { createPortal } from "react-dom"
import { ArrowLeft, BookOpen, ChevronRight, Lightbulb } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { SidePanelScroll } from "@/components/ui/SidePanel"
import { PinnedPanel } from "@/features/editor/FilePanel"
import type { BrainstormRef } from "@/lib/domain/brainstorm"
import { ApiError } from "@/lib/backend/api"
import { readStorage, removeStorage, writeStorage } from "@/lib/storage"
import { cn } from "@/lib/utils"
import type { OpenContext } from "./agentContext"
import { OverviewCardView, type OverviewActions } from "./BrainstormCards"
import { BrainstormDocument } from "./BrainstormDocument"
import { documentOf, type DocumentTarget } from "./brainstormDocument"
import { brainstormOverview, type OverviewCard, type OverviewSection, type OverviewSectionKey } from "./brainstormOverview"
import { FactoryDetailWindow } from "./FactoryDetailWindow"
import { useBrainstorm } from "./useBrainstorm"

/** First of the file panel's pinned tabs, before `/btw`. */
const BRAINSTORM_TAB_ORDER = 0
/** localStorage key prefix of the open document, followed by the brainstorm store. */
const DOCUMENT_STORAGE_PREFIX = "brainstorm-document:"
const BUTTON_CLASS = "flex items-center gap-1 rounded-md px-2 py-0.5 text-xs text-ink-muted hover:bg-surface-elevated hover:text-ink"
const SECTION_CLASS = "flex w-full min-w-0 items-center gap-1 rounded px-1 py-0.5 text-left text-xs text-ink-muted hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"

interface FactoryBrainstormProps {
  brainstormRef: BrainstormRef
  onOpenTask: (repo: string, taskId: string) => void
  onOpenContext: OpenContext
}

/** The session's brainstorm as the first tab of the tab's file panel; a new non-null `revealKey` shows it and expands the panel. */
export function FactorySidebar({ revealKey = null, ...props }: FactoryBrainstormProps & { revealKey?: string | null }) {
  return (
    <PinnedPanel id="brainstorm" label="Brainstorm" icon={Lightbulb} order={BRAINSTORM_TAB_ORDER} revealKey={revealKey}>
      {/* Keyed by store so the open document never carries over to another brainstorm. */}
      <FactoryBrainstorm key={props.brainstormRef.store} {...props} />
    </PinnedPanel>
  )
}

function errorMessage(error: unknown): string {
  return error instanceof ApiError || error instanceof Error ? error.message : String(error)
}

/** A section's title row with its count, opening and closing its cards. */
function OverviewSectionView({ section, isOpen, onToggle, children }: {
  section: OverviewSection
  isOpen: boolean
  onToggle: () => void
  children: ReactNode
}) {
  return (
    <section aria-label={section.title} className="flex min-w-0 flex-col gap-2">
      <button type="button" aria-expanded={isOpen} onClick={onToggle} className={SECTION_CLASS}>
        <ChevronRight aria-hidden className={cn("h-3 w-3 shrink-0 text-ink-faint transition-transform", isOpen && "rotate-90")} />
        <span className="font-medium text-ink">{section.title}</span>
        <span className="tabular-nums text-ink-faint">{section.cards.length}</span>
      </button>
      {isOpen && children}
    </section>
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

/** The read error, the Docs row, and the brainstorm's sections of cards, or the open document in their place. */
export function FactoryBrainstorm({ brainstormRef, onOpenTask, onOpenContext }: FactoryBrainstormProps) {
  const brainstorm = useBrainstorm(brainstormRef)
  const storageKey = `${DOCUMENT_STORAGE_PREFIX}${brainstormRef.store}`
  const [refusalsByCardId, setRefusalsByCardId] = useState<Readonly<Record<string, string>>>({})
  const [shownPlanStore, setShownPlanStore] = useState<string | null>(null)
  const [sectionOpenOverrides, setSectionOpenOverrides] = useState<Partial<Record<OverviewSectionKey, boolean>>>({})
  const [openTarget, setOpenTarget] = useState<DocumentTarget | null>(() => readStoredTarget(storageKey))
  const scroller = useRef<HTMLDivElement>(null)
  const listScrollTop = useRef(0)
  const pendingScrollTop = useRef<number | null>(null)
  const answer = brainstorm.brainstorm
  const sections = useMemo(() => (answer === null ? [] : brainstormOverview(answer)), [answer])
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

  useEffect(() => {
    if (openTarget === null) removeStorage(storageKey)
    else writeStorage(storageKey, JSON.stringify(openTarget))
  }, [openTarget, storageKey])

  useLayoutEffect(() => {
    const scrollTop = pendingScrollTop.current
    if (scrollTop === null || scroller.current === null) return
    pendingScrollTop.current = null
    scroller.current.scrollTop = scrollTop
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
  const openTargetDocument = useCallback((target: DocumentTarget) => {
    if (isListShown) listScrollTop.current = scroller.current?.scrollTop ?? 0
    const isOtherDocument = target.documentId !== openTarget?.documentId
    if (isOtherDocument) pendingScrollTop.current = 0
    setOpenTarget(target)
  }, [isListShown, openTarget])
  const backToList = () => {
    pendingScrollTop.current = listScrollTop.current
    setOpenTarget(null)
  }
  const actionsFor = (card: OverviewCard): OverviewActions => ({
    brainstorm,
    run: (action) => runForCard(card.id, action),
    onOpenTask: (taskId) => onOpenTask(brainstormRef.repo, taskId),
    onOpenPlanDetail: setShownPlanStore,
    onOpenDocument: openTargetDocument,
  })
  return (
    <SidePanelScroll className="px-2 pb-3" scrollerRef={scroller}>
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
      {isListShown && (
        <div className="flex min-w-0 flex-col gap-3">
          {sections.map((section) => {
            const isOpen = isSectionOpen(section)
            return (
              <OverviewSectionView key={section.key} section={section} isOpen={isOpen} onToggle={() => setSectionOpen(section.key, !isOpen)}>
                {section.cards.map((card) => (
                  <OverviewCardView key={card.id} card={card} refusal={refusalsByCardId[card.id] ?? null}
                    onDismissRefusal={() => setRefusal(card.id, null)} actions={actionsFor(card)} />
                ))}
              </OverviewSectionView>
            )
          })}
        </div>
      )}
      {brainstorm.readError === null && isListShown && (
        <BrainstormPlaceholder isLoading={answer === null} hasCards={sections.length > 0} />
      )}
      {shownPlanStore !== null && createPortal(
        <FactoryDetailWindow target={{ kind: "architect", id: shownPlanStore }} orchestrators={[]} onClose={() => setShownPlanStore(null)} />,
        document.body,
      )}
    </SidePanelScroll>
  )
}

/** What the tab says instead of an empty view: still loading, or no card to show. */
function BrainstormPlaceholder({ isLoading, hasCards }: { isLoading: boolean; hasCards: boolean }) {
  if (isLoading) return <p className="px-2 py-1 text-xs text-ink-faint">Loading the brainstorm…</p>
  if (hasCards) return null
  return <p className="px-2 py-1 text-xs text-ink-faint">No cards to show.</p>
}
