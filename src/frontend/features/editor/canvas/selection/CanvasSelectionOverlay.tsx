// Selection overlays of the canvas: the lasso outline, its buttons, the lasso being drawn and the screenshot rectangle.
"use client"

import { Copy, Trash2 } from "lucide-react"
import type { Poly, SelBox } from "@/features/editor/canvas/selection/canvasSelection"
import type { DragPress } from "@/features/editor/canvas/selection/useCanvasDrag"
import type { CanvasShape } from "@/lib/domain/canvasDocument"
import { shapeOutline } from "@/lib/diagramDrawing"
import type { Point } from "@/lib/domain/edgeRouting"
import { inkColor, strokePath, type StrokeData } from "@/lib/drawing"

interface CanvasSelectionOutlineProps {
  lasso: Poly
  bounds: SelBox
  strokes: StrokeData[]
  /** How far a move has taken the strokes from their points. */
  strokeOffset: Point
  shapes: CanvasShape[]
  selectedIds: Set<string>
  /** A drag is going on: the selected strokes are drawn here while the ink layer hides them. */
  isDragged: boolean
  scale: number
  onDragStart: (handle: "move" | "resize", press: DragPress) => void
}

/** The outlines of the selected strokes and shapes and their lasso, which is dragged to move them; its bottom-right handle scales them. */
export function CanvasSelectionOutline({ lasso, bounds: b, strokes, strokeOffset, shapes, selectedIds, isDragged, scale, onDragStart }: CanvasSelectionOutlineProps) {
  const screenPx = 1 / scale
  const grabSize = 13 * screenPx
  const dotSize = 5 * screenPx
  const outline = { fill: "none", stroke: "var(--ink)", strokeWidth: 1.5 * screenPx, strokeDasharray: `${3 * screenPx} ${3 * screenPx}` }
  return (
    <>
      <g transform={`translate(${strokeOffset.x},${strokeOffset.y})`}>
        {strokes.filter((s) => selectedIds.has(s.id)).map((s) => {
          const d = strokePath(s)
          if (!d) return null
          return (
            <g key={`sel-${s.id}`}>
              {isDragged && <path d={d} fill={inkColor(s.color)} className={s.highlight ? "ink-highlight" : undefined} />}
              <path d={d} {...outline} />
            </g>
          )
        })}
      </g>
      {shapes.filter((shape) => selectedIds.has(shape.id)).map((shape) => <path key={`sel-${shape.id}`} d={shapeOutline(shape)} {...outline} />)}
      <path
        d={`M ${lasso.map(([x, y]) => `${x},${y}`).join(" L ")} Z`}
        fill="var(--ink-faint)" fillOpacity={0.08}
        stroke="var(--ink-muted)" strokeWidth={screenPx} strokeDasharray={`${4 * screenPx} ${4 * screenPx}`}
        style={{ cursor: "grab", pointerEvents: "all" }}
        onPointerDown={(e) => { e.stopPropagation(); onDragStart("move", e) }}
      />
      <g
        style={{ cursor: "nwse-resize" }}
        onPointerDown={(e) => { e.stopPropagation(); onDragStart("resize", e) }}
      >
        <rect x={b.x + b.w - grabSize / 2} y={b.y + b.h - grabSize / 2} width={grabSize} height={grabSize} fill="transparent" />
        <rect
          x={b.x + b.w - dotSize / 2} y={b.y + b.h - dotSize / 2} width={dotSize} height={dotSize} rx={1.5 * screenPx}
          fill="var(--paper)" stroke="var(--ink-muted)" strokeWidth={screenPx}
          style={{ pointerEvents: "none" }}
        />
      </g>
    </>
  )
}

/** Copy and delete buttons just above the selection, in screen coordinates. */
export function CanvasSelectionActions({ bounds, scale, offset, onCopy, onDelete }: {
  bounds: SelBox
  scale: number
  offset: Point
  onCopy: () => void
  onDelete: () => void
}) {
  return (
    <div
      className="pointer-events-auto absolute z-10 flex items-center gap-1 -translate-y-full"
      style={{ left: bounds.x * scale + offset.x, top: bounds.y * scale + offset.y - 6 }}
    >
      <button aria-label="Copy selection"
        onPointerDown={(e) => e.stopPropagation()}
        onClick={(e) => { e.stopPropagation(); onCopy() }}
        className="rounded-full p-1 bg-paper border border-divider-strong text-ink-faint hover:text-ink shadow-[var(--shadow-lg)] transition-colors"
      >
        <Copy className="h-3 w-3" />
      </button>
      <button aria-label="Delete selection"
        onPointerDown={(e) => e.stopPropagation()}
        onClick={(e) => { e.stopPropagation(); onDelete() }}
        className="rounded-full p-1 bg-paper border border-divider-strong text-ink-faint hover:text-danger shadow-[var(--shadow-lg)] transition-colors"
      >
        <Trash2 className="h-3 w-3" />
      </button>
    </div>
  )
}

export function CanvasLassoTrace({ points, scale }: { points: Poly; scale: number }) {
  if (points.length < 2) return null
  return (
    <path
      d={`M ${points.map(([x, y]) => `${x},${y}`).join(" L ")}`}
      fill="none"
      stroke="var(--ink-muted)" strokeWidth={1.5 / scale} strokeDasharray={`${4 / scale} ${4 / scale}`}
      style={{ pointerEvents: "none" }}
    />
  )
}

/** Screenshot rectangle between two canvas points, in screen coordinates. */
export function CanvasScreenshotBox({ from, to, scale, offset }: { from: [number, number]; to: [number, number]; scale: number; offset: Point }) {
  return (
    <div
      data-testid="screenshot-selection"
      className="absolute z-10 pointer-events-none border-[1.5px] border-dashed border-ink bg-ink/5"
      style={{
        left: Math.min(from[0], to[0]) * scale + offset.x,
        top: Math.min(from[1], to[1]) * scale + offset.y,
        width: Math.abs(to[0] - from[0]) * scale,
        height: Math.abs(to[1] - from[1]) * scale,
      }}
    />
  )
}
