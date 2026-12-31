// The border, fill and state of one card in a diagram; it fills its React Flow node and does not clip its content.
// Who colours the border sets `--diagram-card-ink` to the same colour; `--diagram-card-weight` is the border's width.
"use client"

import { useMemo, useRef, type ComponentPropsWithRef, type ReactNode } from "react"
import { useNodeId } from "@xyflow/react"
import { useElementSize } from "@/hooks/useElementSize"
import { sketchedFrame } from "@/lib/diagramDrawing"
import { DEVICE_SETTINGS, useDeviceSetting } from "@/lib/settings/deviceSettings"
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

/** The card's edge traced twice by hand, in place of its border. */
function SketchOutline() {
  const boxRef = useRef<HTMLDivElement>(null)
  const { width, height } = useElementSize(boxRef)
  const nodeId = useNodeId() ?? ""
  const strokes = useMemo(() => width && height ? sketchedFrame(nodeId, width, height) : [], [nodeId, width, height])
  return (
    <div ref={boxRef} aria-hidden="true" className="diagram-card-sketch pointer-events-none absolute -inset-px">
      <svg className="h-full w-full overflow-visible">{strokes.map((d, index) => <path key={index} d={d} />)}</svg>
    </div>
  )
}

export function DiagramCard({ kind, header, selected = false, emphasis = "normal", className, children, ...domProps }: DiagramCardProps) {
  const isFrame = kind === "frame"
  const [look] = useDeviceSetting(DEVICE_SETTINGS.graphLook)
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
      {look === "sketch" && <SketchOutline />}
    </div>
  )
}
