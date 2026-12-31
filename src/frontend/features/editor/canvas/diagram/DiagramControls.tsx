// What floats over the canvas's diagram: the bar of the selected shape or connection, and the field that edits its text.
"use client"

import { useEffect, useRef, type ReactNode } from "react"
import { Copy, Minus, Square, Trash2, type LucideIcon } from "lucide-react"
import { SEPARATOR, ToolButton } from "@/components/ui/ToolbarButtons"
import { diagramColor } from "@/components/diagram/DiagramShapes"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { diagramFontFamily, diagramFontSize, fittingHeight, layoutShapeText } from "@/lib/diagramDrawing"
import { DIAGRAM_COLORS, type CanvasConnection, type CanvasShape, type ShapeFill } from "@/lib/domain/canvasDocument"
import type { ConnectionLine, DiagramLook } from "@/lib/domain/diagramGeometry"
import type { Point } from "@/lib/domain/edgeRouting"
import { cn } from "@/lib/utils"
import type { Diagram } from "./useDiagram"

const DashedLine = ((props) => <Minus {...props} strokeDasharray="4 4" />) as LucideIcon
const TintedSquare = ((props) => <Square {...props} fill="currentColor" fillOpacity={0.2} />) as LucideIcon
const ShadedSquare = ((props) => <Square {...props} fill="currentColor" fillOpacity={0.6} />) as LucideIcon

const FILLS: { fill: ShapeFill; label: string; icon: LucideIcon }[] = [
  { fill: "tint", label: "Tinted", icon: TintedSquare },
  { fill: "hatch", label: "Shaded", icon: ShadedSquare },
  { fill: "none", label: "Outline only", icon: Square },
]
const BAR_GAP_PX = 34 // clears the connect dot
const LABEL_WIDTH = 160

interface DiagramControlsProps {
  shapes: CanvasShape[]
  connections: CanvasConnection[]
  lines: Map<string, ConnectionLine>
  look: DiagramLook
  measure: (text: string) => number
  scale: number
  offset: Point
  diagram: Diagram
}

export function DiagramControls({ shapes, connections, lines, look, measure, scale, offset, diagram }: DiagramControlsProps) {
  const { selectedId, editingId } = diagram
  const shape = shapes.find(({ id }) => id === selectedId)
  const connection = connections.find(({ id }) => id === selectedId)
  const line = connection && lines.get(connection.id)
  const toScreen = ({ x, y }: Point) => ({ left: x * scale + offset.x, top: y * scale + offset.y })
  const isConnecting = diagram.connectionDraft !== null

  if (shape && editingId === shape.id) {
    const { lines: textLines, lineHeight } = layoutShapeText(shape, look, measure)
    return (
      <TextField
        value={shape.text}
        rows={Math.max(1, textLines.length)}
        lineHeight={lineHeight * scale}
        look={look}
        scale={scale}
        style={{ ...toScreen(shape), width: shape.width * scale, height: shape.height * scale }}
        onChange={(text) => diagram.editText(shape.id, text, fittingHeight({ ...shape, text }, look, measure))}
        onDone={diagram.finishEditing}
      />
    )
  }
  if (connection && line && editingId === connection.id) {
    const { left, top } = toScreen(line.labelPoint)
    const width = LABEL_WIDTH * scale
    const lineHeight = diagramFontSize(look) * 1.3 * scale
    return (
      <TextField
        value={connection.label ?? ""}
        rows={1}
        lineHeight={lineHeight}
        look={look}
        scale={scale}
        style={{ left: left - width / 2, top: top - lineHeight / 2, width, height: lineHeight }}
        onChange={(text) => diagram.editText(connection.id, text)}
        onDone={diagram.finishEditing}
      />
    )
  }
  if (isConnecting) return null
  if (shape) {
    return (
      <SelectionBar style={toScreen({ x: shape.x + shape.width / 2, y: shape.y })} color={shape.color} onRecolor={(color) => diagram.recolor(shape.id, color)}>
        {shape.kind !== "sticky" && <>{FILLS.map(({ fill, label, icon }) => <ToolButton key={fill} icon={icon} label={label} toggle active={shape.fill === fill} onClick={() => diagram.setFill(shape.id, fill)} />)}{SEPARATOR}</>}
        <ToolButton icon={Copy} label="Duplicate shape" onClick={() => diagram.duplicate(shape.id)} />
        <ToolButton icon={Trash2} label="Delete shape" onClick={() => diagram.remove(shape.id)} />
      </SelectionBar>
    )
  }
  if (connection && line) {
    return (
      <SelectionBar style={toScreen(line.labelPoint)} color={connection.color} onRecolor={(color) => diagram.recolor(connection.id, color)}>
        <ToolButton icon={DashedLine} label="Dashed" toggle active={!!connection.dashed} onClick={() => diagram.toggleDashed(connection.id)} />
        <ToolButton icon={Trash2} label="Delete connection" onClick={() => diagram.remove(connection.id)} />
      </SelectionBar>
    )
  }
  return null
}

function SelectionBar({ style, color, onRecolor, children }: {
  style: { left: number; top: number }
  color: CanvasShape["color"]
  onRecolor: (color: CanvasShape["color"]) => void
  children: ReactNode
}) {
  return (
    <div
      role="toolbar"
      aria-label="Selected shape"
      className="pointer-events-auto absolute z-20 flex -translate-x-1/2 -translate-y-full items-center gap-0.5 rounded-xl border border-divider bg-surface p-1 shadow-[var(--shadow-lg)]"
      style={{ left: style.left, top: style.top - BAR_GAP_PX }}
      onPointerDown={(event) => event.stopPropagation()}
    >
      {DIAGRAM_COLORS.map((name) => (
        <button
          key={name}
          type="button"
          aria-label={`Colour ${name}`}
          aria-pressed={name === color}
          onClick={() => onRecolor(name)}
          className={cn("rounded-full p-1 transition-colors hover:bg-hover", name === color && "bg-hover-strong")}
        >
          <span className="block h-3 w-3 rounded-full" style={{ backgroundColor: diagramColor(name) }} />
        </button>
      ))}
      {SEPARATOR}
      {children}
    </div>
  )
}

/** Enter or Escape ends it, Shift+Enter breaks the line. */
function TextField({ value, rows, lineHeight, look, scale, style, onChange, onDone }: {
  value: string
  rows: number
  lineHeight: number
  look: DiagramLook
  scale: number
  style: { left: number; top: number; width: number; height: number }
  onChange: (text: string) => void
  onDone: () => void
}) {
  const textareaRef = useRef<HTMLTextAreaElement>(null)
  useEscapeLayer(() => textareaRef.current?.blur(), true)
  useEffect(() => {
    const textarea = textareaRef.current
    textarea?.focus({ preventScroll: true })
    textarea?.setSelectionRange(textarea.value.length, textarea.value.length)
  }, [])
  return (
    <div className="pointer-events-auto absolute z-20 flex items-center" style={style} onPointerDown={(event) => event.stopPropagation()}>
      <textarea
        ref={textareaRef}
        aria-label="Shape text"
        value={value}
        rows={rows}
        spellCheck={false}
        onChange={(event) => onChange(event.target.value)}
        onBlur={onDone}
        onKeyDown={(event) => {
          event.stopPropagation()
          if (event.key === "Enter" && !event.shiftKey) {
            event.preventDefault()
            event.currentTarget.blur()
          }
        }}
        className="w-full resize-none overflow-hidden bg-transparent px-[5%] text-center text-ink outline-none"
        style={{ fontFamily: diagramFontFamily(look), fontSize: diagramFontSize(look) * scale, lineHeight: `${lineHeight}px` }}
      />
    </div>
  )
}
