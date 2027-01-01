// The overview behind a button in the canvas's corner: all content, with the visible part framed. A press or drag on it moves there.
"use client"

import { memo, useMemo, useState, type PointerEvent as ReactPointerEvent } from "react"
import { Map as MapIcon } from "lucide-react"
import { diagramColor } from "@/components/diagram/DiagramShapes"
import { ToolButton } from "@/components/ui/ToolbarButtons"
import { useStore } from "@/hooks/useStore"
import { shapeOutline } from "@/lib/diagramDrawing"
import { attachmentHeight, contentBounds, frameHeight, inkBounds } from "@/lib/domain/canvasBounds"
import type { CanvasDocument } from "@/lib/domain/canvasDocument"
import type { Point } from "@/lib/domain/edgeRouting"
import { CanvasStrokeLayer } from "@/features/editor/canvas/ink/CanvasStrokeLayer"
import type { LiveCamera } from "./liveCamera"

const WIDTH = 160
const HEIGHT = 104
const PADDING = 8

interface CanvasMinimapProps {
  doc: CanvasDocument
  camera: LiveCamera
  canvasSize: { width: number; height: number }
  onJump: (point: Point) => void
}

export function CanvasMinimap(props: CanvasMinimapProps) {
  const [isOpen, setIsOpen] = useState(false)
  const { strokes, shapes, texts, frames, attachments } = props.doc
  const isEmpty = [strokes, shapes, texts, frames, attachments].every((contents) => contents.length === 0)
  if (isEmpty) return null
  return (
    // A press here must not draw on the canvas below
    <div className="absolute bottom-3 right-3 z-10 flex flex-col items-end gap-1" onPointerDown={(event) => event.stopPropagation()}>
      {isOpen && <Minimap {...props} />}
      <ToolButton icon={MapIcon} label="Overview" active={isOpen} aria-expanded={isOpen} onClick={() => setIsOpen(!isOpen)} />
    </div>
  )
}

function Minimap({ doc, camera, canvasSize, onJump }: CanvasMinimapProps) {
  // Apart from the rest: a drag changes the document on every move, but not its ink
  const ink = useMemo(() => inkBounds(doc.strokes), [doc.strokes])
  const bounds = useMemo(() => contentBounds(doc, ink), [doc, ink])
  const { offset, scale } = useStore(camera)
  if (!bounds) return null

  const contentWidth = Math.max(1, bounds.maxX - bounds.minX)
  const contentHeight = Math.max(1, bounds.maxY - bounds.minY)
  const shrink = Math.min((WIDTH - 2 * PADDING) / contentWidth, (HEIGHT - 2 * PADDING) / contentHeight)
  const origin = { x: (WIDTH - contentWidth * shrink) / 2 - bounds.minX * shrink, y: (HEIGHT - contentHeight * shrink) / 2 - bounds.minY * shrink }
  const view = {
    x: origin.x + (-offset.x / scale) * shrink,
    y: origin.y + (-offset.y / scale) * shrink,
    width: (canvasSize.width / scale) * shrink,
    height: (canvasSize.height / scale) * shrink,
  }

  const jump = (event: ReactPointerEvent<SVGSVGElement>) => {
    const rect = event.currentTarget.getBoundingClientRect()
    onJump({ x: (event.clientX - rect.left - origin.x) / shrink, y: (event.clientY - rect.top - origin.y) / shrink })
  }
  return (
    <svg
      role="img"
      aria-label="Map of the canvas"
      width={WIDTH} height={HEIGHT}
      className="cursor-pointer rounded-lg border border-divider bg-surface/90"
      onPointerDown={(event) => {
        event.currentTarget.setPointerCapture(event.pointerId)
        jump(event)
      }}
      // Only a drag that began here: one from the canvas may cross this corner
      onPointerMove={(event) => { if (event.currentTarget.hasPointerCapture(event.pointerId)) jump(event) }}
    >
      <g transform={`translate(${origin.x} ${origin.y}) scale(${shrink})`}>
        <MinimapBoxes doc={doc} />
        <CanvasStrokeLayer strokes={doc.strokes} hidden={null} />
      </g>
      <rect {...view} rx={2} fill="var(--hover-overlay)" stroke="var(--ink-subtle)" strokeWidth={1} />
    </svg>
  )
}

const MinimapBoxes = memo(function MinimapBoxes({ doc }: { doc: CanvasDocument }) {
  const boxes = [
    ...doc.frames.map((frame) => ({ ...frame, height: frameHeight(frame) })),
    ...doc.attachments.map((attachment) => ({ ...attachment, height: attachmentHeight(attachment) })),
    ...doc.texts,
  ]
  return (
    <>
      {boxes.map(({ id, x, y, width, height }) => <rect key={id} x={x} y={y} width={width} height={height} fill="var(--ink-faint)" opacity={0.3} />)}
      {doc.shapes.map((shape) => <path key={shape.id} d={shapeOutline(shape)} fill={diagramColor(shape.color)} opacity={0.6} />)}
    </>
  )
})
