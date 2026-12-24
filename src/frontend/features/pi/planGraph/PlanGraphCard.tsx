// A card of the plan graph as a React Flow node: one look for plans, waves and tasks, closed as a box, open as the header of its frame.
// - Its two buttons are all that takes the pointer: the body of an open frame belongs to the surface, so pressing it clears the selection
// - The open control sits at the left edge, the one spot that stays in place when the card grows into a frame
// - Sizes come from planGraphLayout, never from the content: the title is cut to the lines that fit
// - The state's words and tone come from planGraphModel; the tone also draws the border, readable when zoomed far out
"use client"

import { createContext, memo, useContext, type FocusEvent } from "react"
import { Handle, Position, type Node, type NodeProps } from "@xyflow/react"
import { ChevronDown, ChevronRight } from "lucide-react"
import { cn } from "@/lib/utils"
import { FRAME_HEADER_HEIGHT } from "./planGraphLayout"
import { stateLook, type GraphCard, type StateTone } from "./planGraphModel"
import { StateDot } from "./StateDot"

/** `isDimmed`: another card is selected and this one is not in its chain. */
export type PlanGraphCardNode = Node<{ card: GraphCard; isSelected: boolean; isDimmed: boolean }, "plan-graph-card">

export interface CardActions {
  onSelect: (id: string) => void
  onToggle: (id: string) => void
  /** The keyboard focus reached one of the card's buttons. */
  onReach: (id: string) => void
}

/** What a card's buttons do, provided by the surface. */
export const CardActionsContext = createContext<CardActions>({ onSelect: () => {}, onToggle: () => {}, onReach: () => {} })

const BORDER_CLASS: Record<StateTone, string> = {
  done: "border-divider",
  running: "border-ink-muted",
  waiting: "border-dashed border-ink-subtle",
  owner: "border-warning",
  quiet: "border-divider",
}
const LABEL_CLASS: Record<StateTone, string> = {
  done: "text-ink-subtle",
  running: "text-ink",
  waiting: "text-ink-muted",
  owner: "text-warning",
  quiet: "text-ink-subtle",
}
const BUTTON_CLASS = "pointer-events-auto h-full touch-none rounded-lg transition-colors hover:bg-hover focus-visible:outline focus-visible:outline-2 focus-visible:outline-ink-muted"

export const PlanGraphCard = memo(function PlanGraphCard({ data: { card, isSelected, isDimmed } }: NodeProps<PlanGraphCardNode>) {
  const { onSelect, onToggle, onReach } = useContext(CardActionsContext)
  const { id, node, isOpen, canOpen } = card
  const { label, tone } = stateLook(node.state)
  const isEnded = tone === "done" || tone === "quiet"
  const Chevron = isOpen ? ChevronDown : ChevronRight
  const handleFocus = (event: FocusEvent) => {
    if (event.target.matches(":focus-visible")) onReach(id)
  }

  return (
    <div data-plan-graph-card onFocus={handleFocus} className={cn(
      "box-border h-full w-full rounded-lg border text-xs transition-opacity motion-reduce:transition-none",
      isOpen ? "bg-hover" : "bg-card",
      BORDER_CLASS[tone],
      isSelected && "outline outline-2 outline-offset-2 outline-ink",
      isDimmed && "opacity-30",
    )}>
      {/* React Flow draws no edge without them; where a connection meets the card follows from its route */}
      <Handle type="target" position={Position.Left} isConnectable={false} className="invisible" />
      <Handle type="source" position={Position.Right} isConnectable={false} className="invisible" />
      <div className="flex min-w-0" style={{ height: FRAME_HEADER_HEIGHT - 2 }}>
        {canOpen && (
          <button type="button" aria-label={`${isOpen ? "Close" : "Open"} ${node.title}`} aria-expanded={isOpen} onClick={() => onToggle(id)}
            className={cn(BUTTON_CLASS, "flex w-7 shrink-0 justify-center pt-2.5 text-ink-subtle hover:text-ink")}>
            <Chevron aria-hidden className="h-3.5 w-3.5" />
          </button>
        )}
        <button type="button" aria-pressed={isSelected} onClick={() => onSelect(id)}
          className={cn(BUTTON_CLASS, "flex min-w-0 flex-1 flex-col justify-between py-2 pr-2.5 text-left", canOpen ? "pl-0.5" : "pl-2.5")}>
          <span className={cn("line-clamp-3 break-words leading-4", isEnded ? "text-ink-muted" : "font-medium text-ink")}>{node.title}</span>
          <span className="flex w-full min-w-0 items-center gap-1.5 text-[11px] leading-4">
            <StateDot tone={tone} />
            <span className={cn("min-w-0 truncate", LABEL_CLASS[tone])}>{label}</span>
            {node.progress && <span className="ml-auto shrink-0 tabular-nums text-ink-subtle">{node.progress.done}/{node.progress.total}</span>}
          </span>
        </button>
      </div>
    </div>
  )
})
