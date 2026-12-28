// The border, fill and state of one card in a diagram; it fills its React Flow node and does not clip its content.
// Who colours the border sets `--diagram-card-ink` to the same colour; `--diagram-card-weight` is the border's width.
"use client"

import type { ComponentPropsWithRef, ReactNode } from "react"
import { cn } from "@/lib/utils"
import "./DiagramCard.css"

interface DiagramCardProps extends ComponentPropsWithRef<"div"> {
  /** `frame` holds other cards: a header strip above a quiet body they lie on. */
  kind: "card" | "frame"
  /** Shown in a frame only. */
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
      emphasis === "lit" && "diagram-card-lit",
      emphasis === "dimmed" && "opacity-30",
      selected && "diagram-card-selected",
      className,
    )}>
      {isFrame && header && <div className="border-b border-divider">{header}</div>}
      {children}
    </div>
  )
}
