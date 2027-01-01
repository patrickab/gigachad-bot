// The canvas's committed ink as SVG paths.
"use client"

import { memo } from "react"
import { inkBounds } from "@/lib/domain/canvasBounds"
import { inkColor, splitHighlights, strokePath, type StrokeData } from "@/lib/drawing"

// A component of its own, so that React can pause between strokes while it draws many: outlines take long to compute
const CanvasStroke = memo(function CanvasStroke({ stroke }: { stroke: StrokeData }) {
  const outline = strokePath(stroke)
  return outline ? <path d={outline} fill={inkColor(stroke.color)} /> : null
})

/**
 * An invisible box around `strokes`, to be painted before them.
 *
 * Chromium joins the areas under `touch-action: none` of each layer into one. While the grid below fades, the blended
 * highlights force the ink into layers of its own, and joining thousands of outlines takes 30 ms per frame. Inside one
 * box there is nothing to join.
 */
function TouchArea({ strokes }: { strokes: StrokeData[] }) {
  const bounds = inkBounds(strokes)
  if (!bounds) return null
  const { minX, minY, maxX, maxY } = bounds
  return <rect x={minX} y={minY} width={maxX - minX} height={maxY - minY} fill="none" pointerEvents="none" />
}

// Memoized: the ink is the biggest thing on the canvas. Highlights share one translucent group, so overlaps don't stack darker.
export const CanvasStrokeLayer = memo(function CanvasStrokeLayer({ strokes, hidden }: { strokes: StrokeData[]; hidden: Set<string> | null }) {
  const { highlights, pen } = splitHighlights(strokes)
  const paths = (layer: StrokeData[]) => layer.map((stroke) => hidden?.has(stroke.id) ? null : <CanvasStroke key={stroke.id} stroke={stroke} />)
  return (
    <>
      <g className="ink-highlight">
        <TouchArea strokes={highlights} />
        {paths(highlights)}
      </g>
      <TouchArea strokes={pen} />
      {paths(pen)}
    </>
  )
})
