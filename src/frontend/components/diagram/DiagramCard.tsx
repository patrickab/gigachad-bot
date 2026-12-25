// The frame of one card in a diagram drawn with React Flow: border, fill and state, the same for every diagram; what it says is the feature's `children`.
// - Fills its React Flow node, whose `style` (nestedNodes.ts) decides the size
// - Clips nothing: connection handles, resize grips and open lists reach past its edge, so content cuts itself
// - Stands out from the canvas and from the frame it lies in by border, shadow and fill: a card is raised, a frame lightly tinted,
//   so that frames in frames stay apart
// - A feature that colours the border sets the CSS variable `--diagram-card-ink` too: the part added around it takes it.
//   `--diagram-card-weight` is the width of both together (1px), thickened zoomed out
// - Selection is a solid outline, keyboard focus a dashed one (DiagramCard.css, since React Flow puts the focus on the node around the card)
"use client"

import type { ComponentPropsWithRef, ReactNode } from "react"
import { cn } from "@/lib/utils"
import "./DiagramCard.css"

interface DiagramCardProps extends ComponentPropsWithRef<"div"> {
  /** `frame` holds other cards: a header strip above a quiet body they lie on. */
  kind: "card" | "frame"
  /** The strip at the top of a frame. */
  header?: ReactNode
  selected?: boolean
  /** Whether the card belongs to a highlighted chain (`lit`), or another one is highlighted (`dimmed`). */
  emphasis?: "normal" | "lit" | "dimmed"
}

export function DiagramCard({ kind, header, selected = false, emphasis = "normal", className, children, ...domProps }: DiagramCardProps) {
  const isFrame = kind === "frame"
  return (
    <div {...domProps} className={cn(
      "diagram-card relative box-border h-full w-full rounded-lg border border-ink-faint font-sans text-xs text-ink transition-opacity motion-reduce:transition-none",
      isFrame ? "bg-ink/4" : "bg-surface-elevated",
      // Thickens the border outwards, where a thicker border would move the content
      "shadow-[0_0_0_calc(var(--diagram-card-weight,1px)*var(--diagram-stroke-scale,1)-1px)_var(--diagram-card-ink,var(--ink-faint)),var(--shadow-md)]",
      emphasis === "lit" && "border-ink ring-1 ring-ink [--diagram-card-ink:var(--ink)]",
      emphasis === "dimmed" && "opacity-30",
      selected && "diagram-card-selected",
      className,
    )}>
      {isFrame && header && <div className="border-b border-divider">{header}</div>}
      {children}
    </div>
  )
}
