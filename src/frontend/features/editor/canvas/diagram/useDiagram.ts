// Editing of a canvas's diagram: placing, selecting, moving, resizing, connecting and labelling its shapes.
"use client"

import { useCallback, useState, type KeyboardEvent as ReactKeyboardEvent, type RefObject } from "react"
import { MIN_SHAPE_HEIGHT, MIN_SHAPE_WIDTH, canvasEntityId, withoutDrawn, type CanvasConnection, type CanvasDocument, type CanvasShape, type DiagramColor, type ShapeKind } from "@/lib/domain/canvasDocument"
import { shapeAt } from "@/lib/domain/diagramGeometry"
import type { Point } from "@/lib/domain/edgeRouting"
import type { DragPress, DragSession } from "@/features/editor/canvas/selection/useCanvasDrag"
import { isEditableTarget, isModKey } from "@/lib/utils"

/** What the next press on the canvas places. */
export type DiagramTool = ShapeKind | "connection" | "text"

export interface ResizeCorner { x: "left" | "right"; y: "top" | "bottom" }

/** A connection being dragged from a shape to the pointer. */
export interface ConnectionDraft { from: string; to: Point }

const DEFAULT_SIZE: Record<ShapeKind, { width: number; height: number }> = {
  box: { width: 170, height: 70 },
  diamond: { width: 170, height: 110 },
  ellipse: { width: 150, height: 80 },
  sticky: { width: 150, height: 110 },
}
const MIN_DRAWN_SIZE = 16 // a smaller drag is a click, which places the default size
const MIN_CONNECT_TRAVEL = 24 // a shorter drag into empty space adds nothing
const DUPLICATE_OFFSET = 24

export function newShape(kind: ShapeKind, box: Pick<CanvasShape, "x" | "y" | "width" | "height">, color: DiagramColor): CanvasShape {
  return { id: canvasEntityId(), kind, ...box, text: "", color: kind === "sticky" ? "yellow" : color, fill: "tint" }
}

function shapeAround({ x, y }: Point, kind: ShapeKind, color: DiagramColor): CanvasShape {
  const { width, height } = DEFAULT_SIZE[kind]
  return newShape(kind, { x: x - width / 2, y: y - height / 2, width, height }, color)
}

export function newConnection(from: string, to: string, color: DiagramColor): CanvasConnection {
  return { id: canvasEntityId(), from, to, color }
}

function resized(shape: CanvasShape, corner: ResizeCorner, dx: number, dy: number): CanvasShape {
  const width = Math.max(MIN_SHAPE_WIDTH, shape.width + (corner.x === "right" ? dx : -dx))
  const height = Math.max(MIN_SHAPE_HEIGHT, shape.height + (corner.y === "bottom" ? dy : -dy))
  return {
    ...shape,
    width,
    height,
    x: corner.x === "left" ? shape.x + shape.width - width : shape.x,
    y: corner.y === "top" ? shape.y + shape.height - height : shape.y,
  }
}

interface DiagramOptions {
  liveRef: { readonly current: { doc: CanvasDocument } }
  containerRef: RefObject<HTMLDivElement | null>
  screenToCanvas: (clientX: number, clientY: number) => [number, number]
  beginDrag: (session: DragSession, press: DragPress) => void
  commit: (next: CanvasDocument) => void
  applyChange: (next: CanvasDocument) => void
  snapshotOnce: () => void
  snapshotUnlessOpen: () => void
  endGesture: () => void
  addText: (x: number, y: number, text: string) => void
  /** False for a canvas nested in this one, whose key presses bubble up here too. */
  isOwnTarget: (target: EventTarget | null) => boolean
}

export function useDiagram({ liveRef, containerRef, screenToCanvas, beginDrag, commit, applyChange, snapshotOnce, snapshotUnlessOpen, endGesture, addText, isOwnTarget }: DiagramOptions) {
  const [tool, setTool] = useState<DiagramTool | null>(null)
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [editingId, setEditingId] = useState<string | null>(null)
  const [connectionDraft, setConnectionDraft] = useState<ConnectionDraft | null>(null)
  const [placedBox, setPlacedBox] = useState<CanvasShape | null>(null)
  const [color, setColor] = useState<DiagramColor>("blue")

  const clear = useCallback(() => {
    setSelectedId(null)
    setEditingId(null)
  }, [])

  const select = useCallback((id: string) => {
    setSelectedId(id)
    setEditingId(null)
    // Its keys: delete, and typing its text
    containerRef.current?.focus({ preventScroll: true })
  }, [containerRef])

  const edit = useCallback((id: string) => {
    setSelectedId(id)
    setEditingId(id)
  }, [])

  const patchShape = useCallback((id: string, change: (shape: CanvasShape) => CanvasShape): CanvasDocument => {
    const { doc } = liveRef.current
    return { ...doc, shapes: doc.shapes.map((shape) => shape.id === id ? change(shape) : shape) }
  }, [liveRef])

  const patchConnection = useCallback((id: string, change: (connection: CanvasConnection) => CanvasConnection): CanvasDocument => {
    const { doc } = liveRef.current
    return { ...doc, connections: doc.connections.map((connection) => connection.id === id ? change(connection) : connection) }
  }, [liveRef])

  const isShape = (id: string) => liveRef.current.doc.shapes.some((shape) => shape.id === id)

  const addShape = (shape: CanvasShape) => {
    const { doc } = liveRef.current
    commit({ ...doc, shapes: [...doc.shapes, shape] })
    setTool(null)
    edit(shape.id)
  }

  const dragShape = (id: string, press: DragPress, change: (original: CanvasShape, dx: number, dy: number) => CanvasShape) => {
    const original = liveRef.current.doc.shapes.find((shape) => shape.id === id)
    if (!original) return
    beginDrag({
      move: (dx, dy) => {
        snapshotOnce()
        applyChange(patchShape(id, (current) => {
          const { x, y, width, height } = change(original, dx, dy)
          return { ...current, x, y, width, height }
        }))
      },
    }, press)
  }

  const pressShape = (id: string, press: DragPress) => {
    if (editingId === id) return
    select(id)
    dragShape(id, press, (shape, dx, dy) => ({ ...shape, x: shape.x + dx, y: shape.y + dy }))
  }

  const startResize = (id: string, corner: ResizeCorner, press: DragPress) => {
    dragShape(id, press, (shape, dx, dy) => resized(shape, corner, dx, dy))
  }

  /** Ends on another shape to connect both, or in empty space to add a connected box there. */
  const startConnection = (from: string, press: DragPress) => {
    const [startX, startY] = screenToCanvas(press.clientX, press.clientY)
    const source = liveRef.current.doc.shapes.find((shape) => shape.id === from)
    if (!source) return
    beginDrag({
      move: (dx, dy) => setConnectionDraft({ from, to: { x: startX + dx, y: startY + dy } }),
      end: (release) => {
        setConnectionDraft(null)
        if (!release) return
        const [x, y] = screenToCanvas(release.clientX, release.clientY)
        const { doc } = liveRef.current
        const target = shapeAt(doc.shapes, { x, y })
        if (target?.id === from) return
        setTool(null)
        if (target) {
          const connection = newConnection(from, target.id, source.color)
          commit({ ...doc, connections: [...doc.connections, connection] })
          select(connection.id)
        } else if (Math.hypot(x - startX, y - startY) >= MIN_CONNECT_TRAVEL) {
          const shape = shapeAround({ x, y }, "box", source.color)
          commit({ ...doc, shapes: [...doc.shapes, shape], connections: [...doc.connections, newConnection(from, shape.id, source.color)] })
          edit(shape.id)
        }
      },
    }, press)
  }

  /** The press of a chosen tool: a drag draws the shape's box, a click places it. */
  const place = (press: DragPress) => {
    if (!tool) return
    const [startX, startY] = screenToCanvas(press.clientX, press.clientY)
    if (tool === "text") {
      setTool(null)
      addText(startX, startY, "")
      return
    }
    if (tool === "connection") {
      const source = shapeAt(liveRef.current.doc.shapes, { x: startX, y: startY })
      if (source) startConnection(source.id, press)
      return
    }
    let drawn: CanvasShape | null = null
    beginDrag({
      move: (dx, dy) => {
        drawn = newShape(tool, { x: Math.min(startX, startX + dx), y: Math.min(startY, startY + dy), width: Math.abs(dx), height: Math.abs(dy) }, color)
        setPlacedBox(drawn)
      },
      end: (release) => {
        setPlacedBox(null)
        if (!release) return
        const isDrawn = drawn && drawn.width >= MIN_DRAWN_SIZE && drawn.height >= MIN_DRAWN_SIZE
        addShape(isDrawn
          ? { ...drawn!, width: Math.max(MIN_SHAPE_WIDTH, drawn!.width), height: Math.max(MIN_SHAPE_HEIGHT, drawn!.height) }
          : shapeAround({ x: startX, y: startY }, tool, color))
      },
    }, press)
  }

  /** `height` grows a shape whose text no longer fits. */
  const editText = (id: string, text: string, height?: number) => {
    snapshotUnlessOpen()
    applyChange(isShape(id)
      ? patchShape(id, (shape) => ({ ...shape, text, height: Math.max(shape.height, height ?? 0) }))
      : patchConnection(id, (connection) => ({ ...connection, label: text })))
  }

  const finishEditing = () => {
    setEditingId(null)
    endGesture()
  }

  const recolor = (id: string, next: DiagramColor) => {
    setColor(next)
    const { shapes, connections } = liveRef.current.doc
    const current = [...shapes, ...connections].find((entity) => entity.id === id)
    if (!current || current.color === next) return
    commit(isShape(id) ? patchShape(id, (shape) => ({ ...shape, color: next })) : patchConnection(id, (connection) => ({ ...connection, color: next })))
  }

  const setFill = (id: string, fill: CanvasShape["fill"]) => {
    const current = liveRef.current.doc.shapes.find((shape) => shape.id === id)
    if (!current || current.fill === fill) return
    commit(patchShape(id, (shape) => ({ ...shape, fill })))
  }

  const remove = (id: string) => {
    commit(withoutDrawn(liveRef.current.doc, new Set([id])))
    clear()
  }

  const duplicate = (id: string) => {
    const { doc } = liveRef.current
    const original = doc.shapes.find((shape) => shape.id === id)
    if (!original) return
    const copy = { ...original, id: canvasEntityId(), x: original.x + DUPLICATE_OFFSET, y: original.y + DUPLICATE_OFFSET }
    commit({ ...doc, shapes: [...doc.shapes, copy] })
    select(copy.id)
  }

  /** True when the press was meant for the selected shape or connection. */
  const handleKeyDown = (event: ReactKeyboardEvent): boolean => {
    if (!selectedId || editingId || !isOwnTarget(event.target) || isEditableTarget(event.target, { includeSelect: true })) return false
    const { shapes, connections } = liveRef.current.doc
    // Another client may have deleted it
    const isSelectionPresent = [...shapes, ...connections].some(({ id }) => id === selectedId)
    if (!isSelectionPresent) return false
    if (isModKey(event) || event.altKey || event.nativeEvent.isComposing) return false
    if (event.key === "Delete" || event.key === "Backspace") {
      event.preventDefault()
      remove(selectedId)
      return true
    }
    const isTyping = Array.from(event.key).length === 1 && event.key.trim() !== ""
    if (event.key !== "Enter" && !isTyping) return false
    const isPressingButton = event.key === "Enter" && event.target instanceof Element && event.target.closest("button") !== null
    if (isPressingButton) return false
    event.preventDefault()
    if (isTyping) {
      const { shapes, connections } = liveRef.current.doc
      const written = shapes.find(({ id }) => id === selectedId)?.text ?? connections.find(({ id }) => id === selectedId)?.label ?? ""
      editText(selectedId, written + event.key)
    }
    edit(selectedId)
    return true
  }

  return {
    tool, setTool, selectedId, editingId, connectionDraft, placedBox,
    clear, select, edit, pressShape, startResize, startConnection, place, editText, finishEditing, recolor, remove, duplicate, handleKeyDown,
    setFill,
    toggleDashed: (id: string) => commit(patchConnection(id, (connection) => ({ ...connection, dashed: !connection.dashed }))),
  }
}

export type Diagram = ReturnType<typeof useDiagram>
