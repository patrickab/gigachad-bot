// A card of the plan graph as a React Flow node: the same content for plans, waves and tasks, closed as a box, open as the header of its frame.
// - All it shows comes in `data`, which the surface keeps the same object while its content is: the card renders again only for a new one
//   or when zooming reaches another level of detail
// - Zoomed out it shows less in larger type: first title and state, then the state's sign and the title, on a tint where
//   somebody is needed
// - The frame around it is the shared DiagramCard. In a sidebar, a selection never fills: the selected card has the bright title, those of its chain
//   a muted one, all others are dimmed
// - The level shows in the outline alone, readable at every zoom: a plan is the roundest and heaviest, a task square and thin.
//   It stays neutral: the state's sign and word carry the colour
// - An opened plan that is still loading says so in place of its detail, zoomed out of its state; after a failed load the open control loads again
// - Its two buttons are all that takes the pointer: the body of an open frame belongs to the surface, so pressing it clears the selection
// - The open control sits at the left edge, the one spot that stays in place when the card grows into a frame
// - Sizes come from planGraphLayout, never from the content: every text is cut to the lines that fit
// - The arc around the state's dot is the share that is done; the title is shortened (`shortTitle`), the open control is named by the full one
// - Words and tones come from planGraphModel; what blocks a part takes a sign beside the state.
//   What needs the owner takes the state's place, in two words: the details say what it is
// - The content stays in place in the tree when the card opens (not DiagramCard's `header`), else the pressed button would lose the focus
"use client"

import { createContext, memo, useContext, type FocusEvent } from "react"
import { Handle, Position, type Node, type NodeProps } from "@xyflow/react"
import { ChevronDown, ChevronRight, Loader2, RotateCw } from "lucide-react"
import { DiagramCard } from "@/components/diagram/DiagramCard"
import { useDiagramDetail } from "@/components/diagram/useDiagramDetail"
import { cn } from "@/lib/utils"
import { CARD_SIZE, FRAME_HEADER_HEIGHT } from "./planGraphLayout"
import { shortTitle, type CardSummary, type GraphCard, type StateTone } from "./planGraphModel"
import { AT_WORK_TONES, StateDot } from "./StateDot"
import type { WorkKind } from "agent-factory/answers"

/** The load of an opened plan's waves; `failure`: why it failed, null while it runs. */
export interface PartLoad { failure: string | null }

export type PlanGraphCardNode = Node<{
  card: GraphCard
  /** In finished words, so that the clock renders only the cards whose words change. */
  summary: CardSummary
  isSelected: boolean
  /** `lit`: linked to the selected card; `dimmed`: another card is selected and this one is not in its chain. */
  emphasis: "normal" | "lit" | "dimmed"
  partLoad: PartLoad | null
}, "plan-graph-card">

export interface CardActions {
  onSelect: (id: string) => void
  onToggle: (id: string) => void
  /** The keyboard focus reached one of the card's buttons. */
  onReach: (id: string) => void
  /** Load the waves of an opened plan again after a failure. */
  onRetryLoad: (id: string) => void
}

/** What a card's buttons do, provided by the surface. */
export const CardActionsContext = createContext<CardActions>({ onSelect: () => {}, onToggle: () => {}, onReach: () => {}, onRetryLoad: () => {} })

const LEVEL_CLASS: Record<WorkKind, string> = {
  plan: "rounded-3xl [--diagram-card-weight:4px]",
  wave: "rounded-xl [--diagram-card-weight:2px]",
  task: "rounded-xs",
}
const BORDER_CLASS: Record<StateTone, string> = {
  done: "",
  running: "border-ink-faint",
  review: "border-ink-faint",
  merging: "border-ink-faint",
  waiting: "border-dashed border-ink-subtle",
  owner: "border-ink-faint",
  blocked: "border-ink-faint",
  quiet: "",
}
/** Zoomed far out, where signs shrink to a few pixels, the whole card tells what is blocked or needs the owner. */
const FAR_FILL_CLASS: Partial<Record<StateTone, string>> = { owner: "bg-warning/25", blocked: "bg-danger/35" }
const TITLE_CLASS: Record<StateTone, string> = {
  done: "text-ink-subtle", running: "text-ink", review: "text-ink", merging: "text-ink",
  waiting: "text-ink-muted", owner: "text-ink", blocked: "text-ink", quiet: "text-ink-subtle",
}
const LABEL_CLASS: Record<StateTone, string> = {
  done: "text-ink-subtle",
  running: "text-ink-muted",
  review: "text-ink-muted",
  merging: "text-ink-muted",
  waiting: "text-ink-subtle",
  owner: "text-warning",
  blocked: "text-danger",
  quiet: "text-ink-subtle",
}
const ISSUE_LABELS = { owner: "Needs you", blocked: "Blocked" } as const
const BUTTON_CLASS = "pointer-events-auto h-full touch-none rounded-[inherit] transition-colors hover:bg-hover focus-visible:outline-2"

/** Not by its other props: those tell where it lies, which is React Flow's affair. */
const hasSameData = (previous: NodeProps<PlanGraphCardNode>, next: NodeProps<PlanGraphCardNode>) => previous.data === next.data

export const PlanGraphCard = memo(function PlanGraphCard({ data: { card, summary, isSelected, emphasis, partLoad } }: NodeProps<PlanGraphCardNode>) {
  const { onSelect, onToggle, onReach, onRetryLoad } = useContext(CardActionsContext)
  const detail = useDiagramDetail()
  const { id, node, isOpen, canOpen } = card
  const shownSummary = withOwnerAsState(summary)
  const { tone, issueTone } = shownSummary
  // Zoomed far out it would be a target of a few pixels
  const hasOpenControl = canOpen && detail !== "minimal"
  const openControl = openControlOf(isOpen, partLoad)
  const Content = CONTENTS[detail]
  const handleFocus = (event: FocusEvent) => {
    if (event.target.matches(":focus-visible")) onReach(id)
  }

  return (
    <DiagramCard data-plan-graph-card={id} onFocus={handleFocus} kind={isOpen ? "frame" : "card"} emphasis={emphasis === "dimmed" ? "dimmed" : "normal"}
      className={cn(LEVEL_CLASS[node.kind], !isOpen && detail === "minimal" && FAR_FILL_CLASS[issueTone ?? tone], emphasis !== "lit" && BORDER_CLASS[issueTone ?? tone])}>
      {/* React Flow draws no edge without them; where a connection meets the card follows from its route */}
      <Handle type="target" position={Position.Left} isConnectable={false} className="invisible" />
      <Handle type="source" position={Position.Right} isConnectable={false} className="invisible" />
      <div className={cn("flex min-w-0", isOpen ? "rounded-t-[inherit] border-b border-divider" : "rounded-[inherit]")} style={{ height: (isOpen ? FRAME_HEADER_HEIGHT : CARD_SIZE.height) - 2 }}>
        {hasOpenControl && (
          <button type="button" aria-label={`${openControl.verb} ${node.title}`} aria-expanded={isOpen || partLoad !== null} aria-busy={openControl.isLoading}
            onClick={() => (openControl.isRetry ? onRetryLoad : onToggle)(id)}
            className={cn(BUTTON_CLASS, "flex shrink-0 justify-center text-ink-subtle hover:text-ink", detail === "full" ? "w-7 pt-2.5" : "w-9 pt-3")}>
            <openControl.Icon aria-hidden
              className={cn(detail === "full" ? "h-3.5 w-3.5" : "h-6 w-6", openControl.isLoading && "animate-spin motion-reduce:animate-none")} />
          </button>
        )}
        <button type="button" aria-pressed={isSelected} onClick={() => onSelect(id)}
          className={cn(BUTTON_CLASS, "flex min-w-0 flex-1 flex-col overflow-hidden py-2 pr-3 text-left", hasOpenControl ? "pl-0.5" : "pl-3",
            isOpen && detail !== "full" && "justify-center py-0", emphasis === "lit" && "[&_[data-card-title]]:text-ink-muted", isSelected && "[&_[data-card-title]]:text-ink")}>
          <Content title={shortTitle(node)} summary={shownSummary} isOpen={isOpen} partLoad={partLoad} />
        </button>
      </div>
    </DiagramCard>
  )
}, hasSameData)

/** `summary` with "Needs you" as its state where the owner has to act. */
function withOwnerAsState(summary: CardSummary): CardSummary {
  if (summary.issueTone === "owner") return { ...summary, label: ISSUE_LABELS.owner, tone: "owner", issueTone: null, detail: null }
  return summary.tone === "owner" ? { ...summary, detail: null } : summary
}

/** What the control at the card's edge shows and does. */
function openControlOf(isOpen: boolean, partLoad: PartLoad | null) {
  const isLoading = partLoad?.failure === null
  const isRetry = partLoad !== null && !isLoading
  if (isRetry) return { Icon: RotateCw, verb: "Load again:", isLoading, isRetry }
  if (isLoading) return { Icon: Loader2, verb: "Close", isLoading, isRetry }
  return isOpen ? { Icon: ChevronDown, verb: "Close", isLoading, isRetry } : { Icon: ChevronRight, verb: "Open", isLoading, isRetry }
}

function LoadNote({ partLoad: { failure }, className }: { partLoad: PartLoad; className?: string }) {
  if (failure === null) return <span role="status" className={cn("min-w-0 truncate text-ink-subtle", className)}>Loading…</span>
  return <span role="alert" className={cn("min-w-0 truncate text-danger", className)}>Not loaded: {failure}</span>
}

interface CardContentProps { title: string; summary: CardSummary; isOpen: boolean; partLoad: PartLoad | null }

function FullContent({ title, summary: { label, tone, issueTone, detail, progress, doneShare, figures }, isOpen, partLoad }: CardContentProps) {
  const isDetailIssue = issueTone !== null || tone === "blocked"
  const detailLine = partLoad ? <LoadNote partLoad={partLoad} className="block" /> : detail && (
    <span className={cn(
      "min-w-0 break-words", issueTone ? LABEL_CLASS[issueTone] : "text-ink-muted",
      isOpen ? "truncate" : "line-clamp-1 [@container(min-height:32px)]:line-clamp-2",
    )}>
      {issueTone && <StateDot tone={issueTone} className="mr-1.5 align-[-2px]" />}
      {detail}
    </span>
  )
  const figuresLine = figures && <span className="min-w-0 truncate tabular-nums text-ink-subtle">{figures}</span>
  const state = (
    <span className={cn("flex min-w-0 items-center gap-1.5", isOpen && "shrink-0")}>
      <StateDot tone={tone} share={doneShare} />
      <span className={cn("min-w-0 truncate", LABEL_CLASS[tone])}>{label}</span>
      {progress && <span className={cn("shrink-0 tabular-nums text-ink-muted", !isOpen && "ml-auto")}>{progress}</span>}
    </span>
  )
  const titleClass = cn("text-sm font-medium leading-[18px]", TITLE_CLASS[tone])

  // What runs in an open card is in sight below its header, a cause deeper down may not be
  if (isOpen) return <>
    <span data-card-title className={cn("w-full truncate", titleClass)}>{title}</span>
    <span className="mt-auto flex w-full min-w-0 gap-4 leading-4">{state}{isDetailIssue && detailLine}{figuresLine}</span>
  </>
  return (
    <span className="flex h-full w-full min-w-0 flex-col leading-4">
      {state}
      <span data-card-title className={cn("mt-1 line-clamp-2 break-words", titleClass)}>{title}</span>
      {/* A title of one line leaves room for a second one here */}
      <span className="my-0.5 min-h-0 flex-1 [container-type:size]">{detailLine}</span>
      {figuresLine}
    </span>
  )
}

/** Readable from zoom 0.35: the title and what matters most of the state. */
function CompactContent({ title, summary: { label, tone, issueTone, progress, doneShare }, isOpen, partLoad }: CardContentProps) {
  const isProgressShown = AT_WORK_TONES.has(tone) || tone === "owner"
  // Open, the state is a sign alone
  return <>
    <ReducedTitle title={title} tones={[tone]} doneShare={doneShare} isOpen={isOpen} className="text-2xl leading-[27px]" dotClassName="h-5 w-5" />
    {isOpen ? <SpokenState label={label} issueTone={issueTone} /> : (
      <span className="mt-auto flex w-full min-w-0 items-center gap-2 text-[22px] leading-7">
        {issueTone && <StateDot tone={issueTone} className="h-5 w-5" />}
        {partLoad
          ? <LoadNote partLoad={partLoad} />
          : <span className={cn("min-w-0 truncate", LABEL_CLASS[issueTone ?? tone])}>{issueTone ? ISSUE_LABELS[issueTone] : label}</span>}
        {isProgressShown && progress && <span className="ml-auto shrink-0 tabular-nums text-ink-muted">{progress}</span>}
      </span>
    )}
  </>
}

/** A map of the work: the sign of the state, that of an issue, and the title. */
function MinimalContent({ title, summary: { label, tone, issueTone, doneShare }, isOpen }: CardContentProps) {
  return <>
    <ReducedTitle title={title} tones={issueTone ? [tone, issueTone] : [tone]} doneShare={doneShare} isOpen={isOpen}
      className="text-[40px] leading-[44px]" dotClassName={(issueTone ?? tone) in FAR_FILL_CLASS ? "h-10 w-10" : "h-7 w-7"} />
    <SpokenState label={label} issueTone={issueTone} />
  </>
}

/** State and issue in words for screen readers, where the card shows them as signs only. */
function SpokenState({ label, issueTone }: Pick<CardSummary, "label" | "issueTone">) {
  return <span className="sr-only">{issueTone ? `${label}, ${ISSUE_LABELS[issueTone]}` : label}</span>
}

const CONTENTS = { full: FullContent, compact: CompactContent, minimal: MinimalContent }

/** The title with the signs in its first line, so that its second one has the card's whole width. */
function ReducedTitle({ title, tones, doneShare, isOpen, className, dotClassName }: {
  title: string; tones: readonly StateTone[]; doneShare: number | null; isOpen: boolean; className: string; dotClassName: string
}) {
  return (
    <span data-card-title className={cn("w-full font-medium", isOpen ? "truncate" : "line-clamp-2 break-words", TITLE_CLASS[tones[0]], className)}>
      {tones.map((tone) => <StateDot key={tone} tone={tone} share={doneShare} className={cn("mr-2 align-[-0.1em]", dotClassName)} />)}
      {title}
    </span>
  )
}
