// The canvas's committed ink as SVG paths.
"use client"

import { memo } from "react"
import { inkColor, splitHighlights, strokePath, type StrokeData } from "@/lib/drawing"

// Memoized: the ink is the biggest thing on the canvas. Highlights share one translucent group, so overlaps don't stack darker.
export const CanvasStrokeLayer = memo(function CanvasStrokeLayer({ strokes, hidden }: { strokes: StrokeData[]; hidden: Set<string> | null }) {
  const { highlights, pen } = splitHighlights(strokes)
  const paths = (layer: StrokeData[]) => layer.map((stroke) => {
    if (hidden?.has(stroke.id)) return null
    const d = strokePath(stroke)
    return d ? <path key={stroke.id} d={d} fill={inkColor(stroke.color)} /> : null
  })
  return (
    <>
      <g className="ink-highlight">{paths(highlights)}</g>
      {paths(pen)}
    </>
  )
})
