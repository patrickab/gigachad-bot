// The SVG drawing of diagram shapes and connections, in canvas units, for the canvas and the phone's viewer.
"use client"

import { memo, useEffect, useId, useMemo, useState } from "react"
import type { CanvasConnection, CanvasShape, DiagramColor } from "@/lib/domain/canvasDocument"
import { connectionEnds, connectionLine, type ConnectionLine, type DiagramLook } from "@/lib/domain/diagramGeometry"
import { diagramFontFamily, diagramFontSize, diagramTextMeasure, drawnConnection, drawnShape, labelGap, layoutShapeText, type DrawnPath } from "@/lib/diagramDrawing"

const EVERYWHERE = { x: -1e6, y: -1e6, width: 2e6, height: 2e6 }

export const diagramColor = (color: DiagramColor) => `var(--diagram-${color})`

/** Measures text in the look's font, anew once the fonts have loaded. */
export function useDiagramTextMeasure(look: DiagramLook): (text: string) => number {
  const [areFontsLoaded, setAreFontsLoaded] = useState(false)
  useEffect(() => {
    let isMounted = true
    void document.fonts?.ready.then(() => { if (isMounted) setAreFontsLoaded(true) })
    return () => { isMounted = false }
  }, [])
  // eslint-disable-next-line react-hooks/exhaustive-deps -- a loaded font changes what the same measure answers
  return useMemo(() => diagramTextMeasure(look), [look, areFontsLoaded])
}

export function useConnectionLines(shapes: readonly CanvasShape[], connections: readonly CanvasConnection[]): Map<string, ConnectionLine> {
  return useMemo(() => {
    const ends = connectionEnds(shapes, connections)
    return new Map([...ends].map(([id, both]) => [id, connectionLine(both)]))
  }, [shapes, connections])
}

export function DrawnPaths({ paths, color }: { paths: readonly DrawnPath[]; color: DiagramColor }) {
  return paths.map(({ d, fill, strokeWidth, opacity, dash }, index) => (
    <path
      key={index}
      d={d}
      fill={fill === "paper" ? "var(--canvas-lit)" : fill === "hue" ? diagramColor(color) : "none"}
      stroke={strokeWidth ? diagramColor(color) : "none"}
      strokeWidth={strokeWidth}
      strokeDasharray={dash?.join(" ")}
      strokeLinecap="round"
      strokeLinejoin="round"
      opacity={opacity}
    />
  ))
}

export const ShapeDrawing = memo(function ShapeDrawing({ shape, look, measure, isTextHidden = false }: {
  shape: CanvasShape
  look: DiagramLook
  measure: (text: string) => number
  isTextHidden?: boolean
}) {
  const { lines, fontSize, lineHeight } = layoutShapeText(shape, look, measure)
  const centreX = shape.x + shape.width / 2
  const centreY = shape.y + shape.height / 2
  return (
    <>
      <DrawnPaths paths={drawnShape(shape, look)} color={shape.color} />
      {!isTextHidden && lines.map((line, index) => (
        <text
          key={index}
          x={centreX} y={centreY + (index - (lines.length - 1) / 2) * lineHeight}
          textAnchor="middle" dominantBaseline="central" fill="var(--ink)" fontSize={fontSize}
          style={{ fontFamily: diagramFontFamily(look), pointerEvents: "none" }}
        >
          {line}
        </text>
      ))}
    </>
  )
})

export const ConnectionDrawing = memo(function ConnectionDrawing({ connection, line, look, measure, isLabelHidden = false }: {
  connection: CanvasConnection
  line: ConnectionLine
  look: DiagramLook
  measure: (text: string) => number
  isLabelHidden?: boolean
}) {
  const maskId = useId()
  const { x, y } = line.labelPoint
  return (
    <>
      {/* Cuts the line behind its label, as no paint would match the canvas's grain */}
      {connection.label && (
        <mask id={maskId} maskUnits="userSpaceOnUse" {...EVERYWHERE}>
          <rect {...EVERYWHERE} fill="white" />
          <rect {...labelGap(connection.label, line.labelPoint, look, measure)} fill="black" />
        </mask>
      )}
      <g mask={connection.label ? `url(#${maskId})` : undefined}>
        <DrawnPaths paths={drawnConnection(line, !!connection.dashed)} color={connection.color} />
      </g>
      {connection.label && !isLabelHidden && (
        <text
          x={x} y={y}
          textAnchor="middle" dominantBaseline="central" fill="var(--ink-muted)" fontSize={diagramFontSize(look) - 1}
          style={{ fontFamily: diagramFontFamily(look), pointerEvents: "none" }}
        >
          {connection.label}
        </text>
      )}
    </>
  )
})
