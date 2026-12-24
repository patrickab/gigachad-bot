// A card of the plan graph as a React Flow node: one look for plans, waves and tasks, closed as a box, open as the header of its frame.
// - Its two buttons are all that takes the pointer: the body of an open frame belongs to the surface, so pressing it clears the selection
// - The open control sits at the left edge, the one spot that stays in place when the card grows into a frame
// - Sizes come from planGraphLayout, never from the content: the title is cut to the lines that fit
// - The line at its edge is the share that is done; the title is shortened (`shortTitle`), its buttons are named by the full one
// - The state's words and tone come from planGraphModel; the tone also draws the border, readable when zoomed far out
"use client"

import { createContext, memo, useContext, type FocusEvent } from "react"
import { Handle, Position, type Node, type NodeProps } from "@xyflow/react"
import { ChevronDown, ChevronRight } from "lucide-react"
import { cn } from "@/lib/utils"
import type { WorkNode } from "agent-factory/answers"
import { CARD_SIZE, FRAME_HEADER_HEIGHT } from "./planGraphLayout"
import { figuresOf, shortTitle, stateLook, waitLabel, type GraphCard, type NodeFacts, type StateTone } from "./planGraphModel"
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

/** The figures the cards show beside `work`; apart from the node data, so that the clock does not lay the graph out again. */
export const CardFactsContext = createContext<{
  factsById: ReadonlyMap<string, NodeFacts>; nodeById: ReadonlyMap<string, WorkNode>; nowMs: number
}>({ factsById: new Map(), nodeById: new Map(), nowMs: 0 })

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
  const { factsById, nodeById, nowMs } = useContext(CardFactsContext)
  const { id, node, isOpen, canOpen } = card
  const { label, tone } = stateLook(node.state)
  const facts = factsById.get(id)
  const isEnded = tone === "done" || tone === "quiet"
  const Chevron = isOpen ? ChevronDown : ChevronRight
  const figures = figuresOf(facts, nowMs).join(" · ")
  const handleFocus = (event: FocusEvent) => {
    if (event.target.matches(":focus-visible")) onReach(id)
  }

  return (
    <div data-plan-graph-card onFocus={handleFocus} className={cn(
      "relative box-border h-full w-full overflow-hidden rounded-lg border text-xs transition-opacity motion-reduce:transition-none",
      isOpen ? "bg-hover" : "bg-card",
      BORDER_CLASS[tone],
      isSelected && "outline outline-2 outline-offset-2 outline-ink",
      isDimmed && "opacity-30",
    )}>
      {/* React Flow draws no edge without them; where a connection meets the card follows from its route */}
      <Handle type="target" position={Position.Left} isConnectable={false} className="invisible" />
      <Handle type="source" position={Position.Right} isConnectable={false} className="invisible" />
      <div className="flex min-w-0" style={{ height: (isOpen ? FRAME_HEADER_HEIGHT : CARD_SIZE.height) - 2 }}>
        {canOpen && (
          <button type="button" aria-label={`${isOpen ? "Close" : "Open"} ${node.title}`} aria-expanded={isOpen} onClick={() => onToggle(id)}
            className={cn(BUTTON_CLASS, "flex w-7 shrink-0 justify-center pt-2.5 text-ink-subtle hover:text-ink")}>
            <Chevron aria-hidden className="h-3.5 w-3.5" />
          </button>
        )}
        <button type="button" aria-pressed={isSelected} onClick={() => onSelect(id)}
          className={cn(BUTTON_CLASS, "flex min-w-0 flex-1 flex-col justify-between py-2 pr-2.5 text-left", canOpen ? "pl-0.5" : "pl-2.5")}>
          <span className={cn("break-words leading-4", isOpen ? "w-full truncate" : "line-clamp-2", isEnded ? "text-ink-muted" : "font-medium text-ink")}>
            {shortTitle(node)}
          </span>
          <span className={cn("flex w-full min-w-0 text-[11px] leading-4", isOpen ? "items-center gap-3" : "flex-col")}>
            <span className={cn("flex min-w-0 items-center gap-1.5", !isOpen && "w-full")}>
              <StateDot tone={tone} />
              <span className={cn("min-w-0 truncate", LABEL_CLASS[tone])}>{waitLabel(node, nodeById) ?? facts?.phase ?? label}</span>
              {node.progress && <span className={cn("shrink-0 tabular-nums text-ink-subtle", !isOpen && "ml-auto")}>{node.progress.done}/{node.progress.total}</span>}
            </span>
            {figures && <span className={cn("min-w-0 truncate tabular-nums text-ink-subtle", !isOpen && "pl-3.5")}>{figures}</span>}
          </span>
        </button>
      </div>
      {!isEnded && !!facts?.doneShare && (
        <span aria-hidden className={cn("pointer-events-none absolute left-0 h-0.5 bg-diff-added transition-[width] duration-500 motion-reduce:transition-none", isOpen ? "top-0" : "bottom-0")}
          style={{ width: `${facts.doneShare * 100}%` }} />
      )}
    </div>
  )
})
