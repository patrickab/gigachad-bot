// The canvas's shapes and connections, pressed to select, move, resize and connect them.
"use client"

import { useRef, type PointerEvent as ReactPointerEvent, type SyntheticEvent } from "react"
import type { CanvasConnection, CanvasShape } from "@/lib/domain/canvasDocument"
import { connectionEnds, connectionLine, isSeeThrough, shapeAt, sidePoint, type ConnectionLine, type DiagramLook } from "@/lib/domain/diagramGeometry"
import { ConnectionDrawing, DrawnPaths, ShapeDrawing } from "@/components/diagram/DiagramShapes"
import { drawnConnection, shapeOutline, shapeTextBox } from "@/lib/diagramDrawing"
import type { Side } from "@/lib/domain/edgeRouting"
import type { ConnectionDraft, Diagram, ResizeCorner } from "./useDiagram"

const CORNERS: ResizeCorner[] = [{ x: "left", y: "top" }, { x: "right", y: "top" }, { x: "right", y: "bottom" }, { x: "left", y: "bottom" }]
const SIDES: Side[] = ["top", "right", "bottom", "left"]
const OUTLINE_GAP_PX = 6
const CONNECT_DOT_GAP_PX = 18
const LINE_HIT_WIDTH_PX = 14

interface DiagramLayerProps {
  shapes: CanvasShape[]
  connections: CanvasConnection[]
  lines: Map<string, ConnectionLine>
  look: DiagramLook
  measure: (text: string) => number
  scale: number
  diagram: Diagram
  /** Presses reach the shapes; off while a pen, eraser or another tool is chosen. */
  isInteractive: boolean
  /** While Space is held a press pans the canvas instead. */
  spaceDown: { readonly current: boolean }
}

export function DiagramLayer({ shapes, connections, lines, look, measure, scale, diagram, isInteractive, spaceDown }: DiagramLayerProps) {
  const { selectedId, editingId, connectionDraft, placedBox } = diagram
  const selectedShape = shapes.find(({ id }) => id === selectedId)
  /** A stylus writes over shapes and a finger pans, so only the mouse presses them; a tap still selects. */
  const isShapePress = (event: ReactPointerEvent) => event.pointerType === "mouse" && event.button === 0 && !spaceDown.current
  // The click that ends a pan reaches the shape it began on, also when Space is let go first
  const isPanPress = useRef(false)
  const skipAfterPan = (event: SyntheticEvent) => { if (isPanPress.current) event.stopPropagation() }
  return (
    // What is painted takes no press, only the hit paths and handles, which turn theirs back on
    <g
      style={{ pointerEvents: "none" }}
      onPointerDownCapture={() => { isPanPress.current = spaceDown.current }}
      onClickCapture={skipAfterPan}
      onDoubleClickCapture={skipAfterPan}
    >
      {connections.map((connection) => {
        const line = lines.get(connection.id)
        if (!line) return null
        return (
          <g
            key={connection.id}
            data-connection={connection.id}
            onPointerDown={(event) => { if (isShapePress(event)) { event.stopPropagation(); diagram.select(connection.id) } }}
            onClick={() => diagram.select(connection.id)}
            onDoubleClick={() => diagram.edit(connection.id)}
          >
            {connection.id === selectedId && <path d={line.path} fill="none" stroke="var(--hover-overlay-strong)" strokeWidth={10} strokeLinecap="round" />}
            <ConnectionDrawing connection={connection} line={line} look={look} measure={measure} isLabelHidden={connection.id === editingId} />
            <path d={line.path} fill="none" stroke="transparent" strokeWidth={LINE_HIT_WIDTH_PX / scale} style={{ pointerEvents: isInteractive ? "stroke" : "none", cursor: "pointer" }} />
          </g>
        )
      })}
      {shapes.map((shape) => (
        <g
          key={shape.id}
          data-shape={shape.id}
          onPointerDown={(event) => { if (isShapePress(event)) { event.stopPropagation(); diagram.pressShape(shape.id, event) } }}
          onClick={() => { if (editingId !== shape.id) diagram.select(shape.id) }}
          onDoubleClick={() => diagram.edit(shape.id)}
        >
          <ShapeDrawing shape={shape} look={look} measure={measure} isTextHidden={shape.id === editingId} />
          {isInteractive && <ShapeHitArea shape={shape} look={look} measure={measure} scale={scale} />}
        </g>
      ))}
      {placedBox && <g opacity={0.7}><ShapeDrawing shape={placedBox} look={look} measure={measure} /></g>}
      {connectionDraft && <DraftConnection draft={connectionDraft} shapes={shapes} />}
      {selectedShape && isInteractive && !connectionDraft && <ShapeHandles shape={selectedShape} scale={scale} diagram={diagram} />}
    </g>
  )
}

/** Takes the presses on a shape: all of it, or only outline and text where one sees through to what it surrounds. */
function ShapeHitArea({ shape, look, measure, scale }: { shape: CanvasShape; look: DiagramLook; measure: (text: string) => number; scale: number }) {
  const outline = shapeOutline(shape)
  if (!isSeeThrough(shape)) return <path d={outline} fill="transparent" style={{ pointerEvents: "all", cursor: "move" }} />
  const textBox = shapeTextBox(shape, look, measure)
  return (
    <>
      <path d={outline} fill="none" stroke="transparent" strokeWidth={LINE_HIT_WIDTH_PX / scale} style={{ pointerEvents: "stroke", cursor: "move" }} />
      {textBox && <rect {...textBox} fill="transparent" style={{ pointerEvents: "all", cursor: "move" }} />}
    </>
  )
}

function DraftConnection({ draft, shapes }: { draft: ConnectionDraft; shapes: CanvasShape[] }) {
  const source = shapes.find(({ id }) => id === draft.from)
  if (!source) return null
  const target = shapeAt(shapes, draft.to)
  const pointer: CanvasShape = { ...source, id: "pointer", kind: "box", ...draft.to, width: 0, height: 0 }
  const end = target && target.id !== source.id ? target : pointer
  const ends = connectionEnds([source, end], [{ id: "draft", from: source.id, to: end.id, color: source.color }]).get("draft")
  return ends ? <DrawnPaths paths={drawnConnection(connectionLine(ends), false)} color={source.color} /> : null
}

function ShapeHandles({ shape, scale, diagram }: { shape: CanvasShape; scale: number; diagram: Diagram }) {
  const screenPx = 1 / scale
  const gap = OUTLINE_GAP_PX * screenPx
  const press = (event: ReactPointerEvent, start: () => void) => {
    event.stopPropagation()
    start()
  }
  return (
    <g>
      <rect
        x={shape.x - gap} y={shape.y - gap} width={shape.width + 2 * gap} height={shape.height + 2 * gap} rx={4 * screenPx}
        fill="none" stroke="var(--ink-faint)" strokeWidth={screenPx} style={{ pointerEvents: "none" }}
      />
      {CORNERS.map((corner) => {
        const x = corner.x === "left" ? shape.x - gap : shape.x + shape.width + gap
        const y = corner.y === "top" ? shape.y - gap : shape.y + shape.height + gap
        const isFalling = (corner.x === "left") === (corner.y === "top")
        return (
          <g key={`${corner.x}-${corner.y}`} data-resize={`${corner.y}-${corner.x}`} style={{ cursor: isFalling ? "nwse-resize" : "nesw-resize", pointerEvents: "all" }}
            onPointerDown={(event) => press(event, () => diagram.startResize(shape.id, corner, event))}>
            <circle cx={x} cy={y} r={9 * screenPx} fill="transparent" />
            <rect x={x - 3.5 * screenPx} y={y - 3.5 * screenPx} width={7 * screenPx} height={7 * screenPx} rx={2 * screenPx} fill="var(--canvas)" stroke="var(--ink-muted)" strokeWidth={screenPx} />
          </g>
        )
      })}
      {SIDES.map((side) => {
        const { x, y } = sidePoint(shape, side, 0.5, CONNECT_DOT_GAP_PX * screenPx)
        return (
          <g key={side} data-connect={side} className="opacity-60 hover:opacity-100" style={{ cursor: "crosshair", pointerEvents: "all" }}
            onPointerDown={(event) => press(event, () => diagram.startConnection(shape.id, event))}>
            <circle cx={x} cy={y} r={10 * screenPx} fill="transparent" />
            <circle cx={x} cy={y} r={3.5 * screenPx} fill="var(--ink-muted)" />
          </g>
        )
      })}
    </g>
  )
}
