// The brainstorm of a factory Pi session as the flat overview (contract brainstorm-overview), the pinned tab of the tab's file panel.
// Sections in model order, each a list of idea and plan cards; a reference opens its card's section and card and scrolls to it.
// Consumes `useBrainstorm` and `brainstormOverview`; opens tasks, a specification's plan detail (FactoryDetailWindow) and the .docs context.
// - Section and card open state lives here, keyed by section key and record id, so it survives brainstorm refreshes
// - A section's state is the owner's toggle, else the model's `isOpenAtFirst`; every card starts closed
// - A failed edit's message is held per card id (contract brainstorm-owner-actions): each card gets its own `run`, so the actions
//   of the card and its lines report there; it survives refreshes and section moves, and drops once its card leaves the overview
// - Only the read error shows at the panel top
// - Props stay as PiTab and its tests use them
"use client"

import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react"
import { createPortal } from "react-dom"
import { BookOpen, ChevronRight, Lightbulb } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { SidePanelScroll } from "@/components/ui/SidePanel"
import { PinnedPanel } from "@/features/editor/FilePanel"
import type { BrainstormRef } from "@/lib/domain/brainstorm"
import { ApiError } from "@/lib/backend/api"
import { cn } from "@/lib/utils"
import type { OpenContext } from "./agentContext"
import { OverviewCardView, type OverviewActions } from "./BrainstormCards"
import { brainstormOverview, type OverviewCard, type OverviewSection, type OverviewSectionKey } from "./brainstormOverview"
import { FactoryDetailWindow } from "./FactoryDetailWindow"
import { useBrainstorm } from "./useBrainstorm"

/** First of the file panel's pinned tabs, before `/btw`. */
const BRAINSTORM_TAB_ORDER = 0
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
      <FactoryBrainstorm {...props} />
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

/** The read error, the Docs row, and the brainstorm's sections of cards, each card with its last refusal. */
export function FactoryBrainstorm({ brainstormRef, onOpenTask, onOpenContext }: FactoryBrainstormProps) {
  const brainstorm = useBrainstorm(brainstormRef)
  const [refusalsByCardId, setRefusalsByCardId] = useState<Readonly<Record<string, string>>>({})
  const [shownPlanStore, setShownPlanStore] = useState<string | null>(null)
  const [sectionOpenOverrides, setSectionOpenOverrides] = useState<Partial<Record<OverviewSectionKey, boolean>>>({})
  const [openCardIds, setOpenCardIds] = useState<ReadonlySet<string>>(() => new Set())
  const pendingScrollCardId = useRef<string | null>(null)
  const sectionList = useRef<HTMLDivElement>(null)
  const answer = brainstorm.brainstorm
  const sections = useMemo(() => (answer === null ? [] : brainstormOverview(answer)), [answer])
  const [prunedForSections, setPrunedForSections] = useState(sections)
  if (answer !== null && prunedForSections !== sections) {
    // Adjusting state during render, not in an effect, so a message never paints for a card already gone.
    setPrunedForSections(sections)
    const cardIds = new Set(sections.flatMap((section) => section.cards.map((card) => card.id)))
    const kept = Object.entries(refusalsByCardId).filter(([cardId]) => cardIds.has(cardId))
    if (kept.length !== Object.keys(refusalsByCardId).length) setRefusalsByCardId(Object.fromEntries(kept))
  }

  useEffect(() => {
    const cardId = pendingScrollCardId.current
    if (cardId === null) return
    pendingScrollCardId.current = null
    const cardElements = [...(sectionList.current?.querySelectorAll<HTMLElement>("[data-card-id]") ?? [])]
    cardElements.find((element) => element.dataset.cardId === cardId)?.scrollIntoView({ block: "nearest", behavior: "smooth" })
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
  const setCardOpen = (cardId: string, isOpen: boolean) => setOpenCardIds((openIds) => {
    const nextIds = new Set(openIds)
    if (isOpen) nextIds.add(cardId)
    else nextIds.delete(cardId)
    return nextIds
  })
  const reveal = (cardId: string) => {
    const section = sections.find((candidate) => candidate.cards.some((card) => card.id === cardId))
    if (section === undefined) return
    setSectionOpen(section.key, true)
    setCardOpen(cardId, true)
    pendingScrollCardId.current = cardId
  }
  const actionsFor = (card: OverviewCard): OverviewActions => ({
    brainstorm,
    run: (action) => runForCard(card.id, action),
    onOpenTask: (taskId) => onOpenTask(brainstormRef.repo, taskId),
    onOpenPlanDetail: setShownPlanStore,
    onReveal: reveal,
  })
  return (
    <SidePanelScroll className="px-2 pb-3">
      {brainstorm.readError !== null && (
        <ErrorText className="whitespace-pre-wrap break-words px-2 py-1">
          The brainstorm could not be read: {brainstorm.readError}
        </ErrorText>
      )}
      <div className="flex items-center gap-1 py-1">
        <button type="button" className={BUTTON_CLASS} onClick={() => onOpenContext({ kind: "docs", repo: brainstormRef.repo })}>
          <BookOpen aria-hidden className="h-3 w-3" />Docs
        </button>
      </div>
      <div ref={sectionList} className="flex min-w-0 flex-col gap-3">
        {sections.map((section) => {
          const isOpen = isSectionOpen(section)
          return (
            <OverviewSectionView key={section.key} section={section} isOpen={isOpen} onToggle={() => setSectionOpen(section.key, !isOpen)}>
              {section.cards.map((card) => {
                const isCardOpen = openCardIds.has(card.id)
                return (
                  <OverviewCardView key={card.id} card={card} section={section.key} isOpen={isCardOpen}
                    onToggle={() => setCardOpen(card.id, !isCardOpen)} refusal={refusalsByCardId[card.id] ?? null}
                    onDismissRefusal={() => setRefusal(card.id, null)} actions={actionsFor(card)} />
                )
              })}
            </OverviewSectionView>
          )
        })}
      </div>
      {brainstorm.readError === null && <BrainstormPlaceholder isLoading={answer === null} hasCards={sections.length > 0} />}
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
