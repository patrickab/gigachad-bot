"use client"

// The brainstorm of a factory Pi session as a card tree with the owner's edits, the pinned tab of the tab's file panel (contract brainstorm-graph).
// Roots come needing the owner first, then by status; a row of status counts filters them. Consumes `useBrainstorm`; opens tasks,
// wave details and agent or .docs contexts.
import { useCallback, useMemo, useState } from "react"
import { createPortal } from "react-dom"
import { BookOpen, Filter, Lightbulb, X } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { TreeActionButton } from "@/components/ui/file-tree/FileTree"
import { SidePanelScroll } from "@/components/ui/SidePanel"
import { PinnedPanel } from "@/features/editor/FilePanel"
import {
  GRAPH_STATUSES, graphCards, openCards, orderTopLevel, statusCounts, type BrainstormRef, type GraphStatus,
} from "@/lib/domain/brainstorm"
import { ApiError } from "@/lib/backend/api"
import { cn } from "@/lib/utils"
import type { OpenContext } from "./agentContext"
import { BrainstormCard, type GraphCardActions } from "./BrainstormCards"
import { FactoryDetailWindow, type FactoryDetailTarget } from "./FactoryDetailWindow"
import { useBrainstorm } from "./useBrainstorm"

/** First of the file panel's pinned tabs, before `/btw`. */
const BRAINSTORM_TAB_ORDER = 0
const BUTTON_CLASS = "flex items-center gap-1 rounded-md px-2 py-0.5 text-xs text-ink-muted hover:bg-surface-elevated hover:text-ink"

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

/** One button per status a root has (or the shown one), with its count; pressed, only roots of that status show. */
function StatusFilter({ counts, shown, onShow }: {
  counts: Record<GraphStatus, number>
  shown: GraphStatus | null
  onShow: (status: GraphStatus | null) => void
}) {
  const statuses = GRAPH_STATUSES.filter((status) => counts[status] > 0 || status === shown)
  return statuses.map((status) => {
    const isShown = status === shown
    return (
      <button key={status} type="button" aria-pressed={isShown} className={cn(BUTTON_CLASS, isShown && "bg-surface-elevated text-ink")}
        onClick={() => onShow(isShown ? null : status)}>
        {status}{" "}<span className="tabular-nums text-ink-faint">{counts[status]}</span>
      </button>
    )
  })
}

/** The last failed edit, the Docs, Only open and status filter row, and the brainstorm's cards. */
export function FactoryBrainstorm({ brainstormRef, onOpenTask, onOpenContext }: FactoryBrainstormProps) {
  const brainstorm = useBrainstorm(brainstormRef)
  const [isOnlyOpen, setIsOnlyOpen] = useState(false)
  const [shownStatus, setShownStatus] = useState<GraphStatus | null>(null)
  const [shownWave, setShownWave] = useState<FactoryDetailTarget | null>(null)
  const [error, setError] = useState<string | null>(null)
  const graph = brainstorm.brainstorm?.graph ?? null
  const allCards = useMemo(() => (graph === null ? [] : orderTopLevel(graphCards(graph))), [graph])
  const counts = useMemo(() => statusCounts(allCards), [allCards])
  const cards = useMemo(() => {
    const ofStatus = shownStatus === null ? allCards : allCards.filter((card) => card.node.status === shownStatus)
    return isOnlyOpen ? openCards(ofStatus) : ofStatus
  }, [allCards, shownStatus, isOnlyOpen])
  const run = useCallback(async (action: () => Promise<unknown>) => {
    try {
      await action()
      setError(null)
      return true
    } catch (failure) {
      setError(errorMessage(failure))
      return false
    }
  }, [])
  const actions: GraphCardActions | null = graph && {
    brainstorm,
    brainstormRef,
    run,
    onOpenTask,
    onOpenWave: (waveId) => setShownWave({ kind: "reviewer", id: waveId }),
    onOpenContext,
  }
  return (
    <SidePanelScroll className="px-2 pb-3">
      {brainstorm.readError !== null && (
        <ErrorText className="whitespace-pre-wrap break-words px-2 py-1">
          The brainstorm could not be read: {brainstorm.readError}
        </ErrorText>
      )}
      {error !== null && (
        <div className="flex items-start gap-1 px-2 py-1">
          <ErrorText className="min-w-0 flex-1 whitespace-pre-wrap break-words">{error}</ErrorText>
          <TreeActionButton icon={X} label="Dismiss" onClick={() => setError(null)} />
        </div>
      )}
      <div className="flex flex-wrap items-center gap-1 py-1">
        <button type="button" className={BUTTON_CLASS} onClick={() => onOpenContext({ kind: "docs", repo: brainstormRef.repo })}>
          <BookOpen aria-hidden className="h-3 w-3" />Docs
        </button>
        <button type="button" aria-pressed={isOnlyOpen} className={cn(BUTTON_CLASS, isOnlyOpen && "bg-surface-elevated text-ink")}
          onClick={() => setIsOnlyOpen((shown) => !shown)}>
          <Filter aria-hidden className="h-3 w-3" />Only open
        </button>
        <StatusFilter counts={counts} shown={shownStatus} onShow={setShownStatus} />
      </div>
      {actions && cards.map((card) => <BrainstormCard key={card.key} card={card} actions={actions} />)}
      {brainstorm.readError === null && <BrainstormPlaceholder isLoading={graph === null} hasCards={cards.length > 0} />}
      {shownWave !== null && createPortal(
        <FactoryDetailWindow target={shownWave} orchestrators={[]} onClose={() => setShownWave(null)} />, document.body,
      )}
    </SidePanelScroll>
  )
}

/** What the tab says instead of an empty view: still loading, or no card left to show. */
function BrainstormPlaceholder({ isLoading, hasCards }: { isLoading: boolean; hasCards: boolean }) {
  if (isLoading) return <p className="px-2 py-1 text-xs text-ink-faint">Loading the brainstorm…</p>
  if (hasCards) return null
  return <p className="px-2 py-1 text-xs text-ink-faint">No cards to show.</p>
}
