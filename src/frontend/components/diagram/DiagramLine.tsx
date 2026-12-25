// The one line of a diagram connection, drawn along given points inside a feature's React Flow edge type.
// - Emphasis, pattern and activity are told apart by width, dashes and dots, not by colour alone; the looks live in DiagramLine.css
// - Dashes are counted from the head, so that dashed lines sharing their last stretch fill the same places
// - Pressable only where React Flow lets elements be selected, i.e. on a surface in `edit` mode
// - The label is HTML in React Flow's label layer, above every line and card, so no crossing line runs through it.
//   Its events still bubble to the edge through React
// - Zoomed out, the label grows and then goes with the detail level, as the cards' text does; one being edited keeps its size on the screen
"use client"

import type { CSSProperties, ReactNode } from "react"
import { EdgeLabelRenderer, useStore } from "@xyflow/react"
import { CORNER_RADIUS, arrowHeadPath, polylineMidpoint, roundedPath, type EdgeStyle, type Point } from "@/lib/domain/edgeRouting"
import { cn } from "@/lib/utils"
import { useDiagramDetail, type DiagramDetail } from "./useDiagramDetail"
import "./DiagramLine.css"

// Wide enough that a curved line flows instead of stepping.
const CURVE_RADIUS = 48

interface DiagramLineProps {
  /** Absolute flow coordinates; fewer than two draw nothing. */
  points: readonly Point[]
  shape?: EdgeStyle
  emphasis?: "normal" | "lit" | "dimmed"
  selected?: boolean
  pattern?: "solid" | "dashed"
  /** Dots travel along the line towards its head; they stand still with reduced motion. */
  isActive?: boolean
  /** A CSS colour in place of the default ink, softened until the line is lit, hovered or selected. */
  color?: string
  /** A head at the last point. */
  arrow?: boolean
  label?: ReactNode
  /** Sets the label above this point, clear of a handle on it, instead of centring it on the line's midpoint. */
  labelAbove?: Point
  /** The label is an input being edited: shown at every zoom, never smaller on the screen than at 100 %. */
  isLabelEdited?: boolean
  /** Drawn in the line's SVG group, above the line. It takes no presses unless it sets `pointer-events` itself. */
  children?: ReactNode
}

/** The gap between a label and the point it sits above. */
const LABEL_LIFT = 10

/** How much larger a label is drawn at a detail level, to stay readable; 0 is not at all. */
const LABEL_SCALE: Record<DiagramDetail, number> = { full: 1, compact: 2, minimal: 0 }

function labelTransform(points: readonly Point[], above: Point | undefined, scale: number): string {
  if (above) return `translate(${above.x}px, ${above.y - LABEL_LIFT}px) scale(${scale}) translate(-50%, -100%)`
  const { x, y } = polylineMidpoint(points)
  return `translate(${x}px, ${y}px) scale(${scale}) translate(-50%, -50%)`
}

/** Emphasis as the stylesheet reads it, a selected line first. */
const lineLook = (emphasis: DiagramLineProps["emphasis"], selected: boolean) => selected ? "selected" : emphasis

/** The zoom in powers of two, so a line renders again only when the zoom doubled or halved. */
const zoomStep = (zoom: number) => 2 ** Math.round(Math.log2(zoom))

function lineVariables(zoom: number, color: string | undefined): CSSProperties {
  const inks = color && { "--line-ink-soft": `color-mix(in oklab, ${color} 75%, var(--paper))`, "--line-ink-strong": color }
  return { "--line-zoom": zoom, ...inks } as CSSProperties
}

export function DiagramLine({ points, shape = "elbow", emphasis = "normal", selected = false, pattern = "solid", isActive = false, color, arrow = true, label, labelAbove, isLabelEdited = false, children }: DiagramLineProps) {
  const isPressable = useStore((state) => state.elementsSelectable)
  const zoom = useStore((state) => zoomStep(state.transform[2]))
  // Only a line whose label is being edited renders again on every zoom step
  const editingScale = useStore((state) => isLabelEdited ? Math.max(1, 1 / state.transform[2]) : 1)
  const detail = useDiagramDetail()
  const labelScale = isLabelEdited ? editingScale : LABEL_SCALE[detail]
  if (points.length < 2) return null
  const radius = shape === "curved" ? CURVE_RADIUS : CORNER_RADIUS
  const path = roundedPath(points, radius)
  const strokePath = pattern === "dashed" ? roundedPath(points.toReversed(), radius) : path

  return <>
    <g className="diagram-line" data-look={lineLook(emphasis, selected)} data-pattern={pattern} style={lineVariables(zoom, color)}>
      <path className="diagram-line-halo" d={path} />
      <path className="diagram-line-stroke" d={strokePath} />
      {isActive && <path className="diagram-line-dots" d={path} />}
      {arrow && <path className="diagram-line-arrow" d={arrowHeadPath(points[points.length - 1], points[points.length - 2])} />}
      {isPressable && <path className="diagram-line-reach react-flow__edge-interaction" d={path} />}
      {children}
    </g>
    {label && labelScale > 0 && (
      <EdgeLabelRenderer>
        <div
          style={{ transform: labelTransform(points, labelAbove, labelScale) }}
          className={cn(
            "diagram-line-label nopan absolute origin-top-left text-xs leading-4",
            selected || emphasis === "lit" ? "text-ink" : "text-ink-muted",
            emphasis === "dimmed" && !selected && "opacity-30",
            isPressable && "pointer-events-auto cursor-pointer",
          )}
        >
          {label}
        </div>
      </EdgeLabelRenderer>
    )}
  </>
}
