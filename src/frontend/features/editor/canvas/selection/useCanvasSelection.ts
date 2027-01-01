// The lasso selection of one canvas, strokes and shapes: picking, move, scale, copy, delete and a drawing dropped from another canvas.
"use client"

import { useCallback, useEffect, useState, type KeyboardEvent as ReactKeyboardEvent, type RefObject } from "react"
import { canvasEntityId, drawingOf, withDrawing, withoutDrawn, type CanvasDocument, type CanvasDrawing } from "@/lib/domain/canvasDocument"
import type { Point } from "@/lib/domain/edgeRouting"
import { polyBounds, resizeBox, scaleDrawn, scalePoly, scaleShapes, shapesInLasso, strokesInLasso, type Poly, type SelBox } from "@/features/editor/canvas/selection/canvasSelection"
import { dropTargetAt, registerDropTarget, remapAcrossCanvases, type DrawingDrop } from "@/features/editor/canvas/attachments/canvasTransfer"
import { inkPoint } from "@/lib/drawing"
import { isEditableTarget } from "@/lib/utils"
import type { DragPress, DragSession } from "./useCanvasDrag"

const COPY_OFFSET_PX = 24 // screen px between a copy and its original

/** The selection as a drag shows it. */
interface DragPreview extends Pick<CanvasDrawing, "strokes" | "shapes"> {
  /** How far to draw the strokes from their points: a move keeps the strokes themselves, whose outlines are costly to compute. */
  strokeOffset: Point
}

interface CanvasSelectionOptions {
  liveRef: { readonly current: { doc: CanvasDocument } }
  containerRef: RefObject<HTMLDivElement | null>
  scaleRef: { readonly current: number }
  offsetRef: { readonly current: Point }
  commit: (next: CanvasDocument) => void
  beginDrag: (session: DragSession, press: DragPress) => void
  /** False for a canvas nested in this one, whose key presses bubble up here too. */
  isOwnTarget: (target: EventTarget | null) => boolean
}

/** A drag only previews the selection: the document is written on release or cancel. */
export function useCanvasSelection({ liveRef, containerRef, scaleRef, offsetRef, commit, beginDrag, isOwnTarget }: CanvasSelectionOptions) {
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set())
  const [lasso, setLasso] = useState<Poly | null>(null)
  const [preview, setPreview] = useState<DragPreview | null>(null)

  const clear = useCallback(() => {
    setSelectedIds((prev) => (prev.size === 0 ? prev : new Set()))
    setLasso(null)
  }, [])

  const dropDrawing = useCallback<DrawingDrop>((incoming, from) => {
    const el = containerRef.current
    if (!el) return
    const to = { rect: el.getBoundingClientRect(), scale: scaleRef.current, offset: offsetRef.current }
    commit(withDrawing(liveRef.current.doc, remapAcrossCanvases(incoming, from, to)))
  }, [containerRef, scaleRef, offsetRef, liveRef, commit])

  useEffect(() => {
    const el = containerRef.current
    return el ? registerDropTarget(el, dropDrawing) : undefined
  }, [containerRef, dropDrawing])

  /** A lasso too short to enclose anything leaves the selection alone. */
  const select = useCallback((points: Poly) => {
    if (points.length < 3) return
    const { strokes, shapes } = liveRef.current.doc
    const picked = new Set([...strokesInLasso(strokes, points), ...shapesInLasso(shapes, points)])
    setSelectedIds(picked)
    setLasso(picked.size > 0 ? points : null)
    // Its key: delete
    containerRef.current?.focus({ preventScroll: true })
  }, [liveRef, containerRef])

  // Every step maps from the originals: repeated relative deltas would drift
  const startDrag = useCallback((handle: "move" | "resize", press: DragPress) => {
    const originals = drawingOf(liveRef.current.doc, selectedIds)
    const origBox = lasso && polyBounds(lasso)
    if (originals.strokes.length + originals.shapes.length === 0 || !lasso || !origBox) return
    const origLasso = lasso.map((p) => [...p] as [number, number])
    let box: SelBox | null = null
    beginDrag({
      move: (dx, dy) => {
        const next = handle === "move" ? { ...origBox, x: origBox.x + dx, y: origBox.y + dy } : resizeBox(origBox, dx, dy)
        box = next
        // Writing the document here would re-serialize the whole canvas on every pointermove
        const cur = liveRef.current.doc
        setPreview(handle === "move"
          ? { strokes: originals.strokes, shapes: scaleShapes(cur.shapes, originals.shapes, origBox, next), strokeOffset: { x: dx, y: dy } }
          : { ...scaleDrawn(cur, originals, origBox, next), strokeOffset: { x: 0, y: 0 } })
        setLasso(scalePoly(origLasso, origBox, next))
      },
      end: (release) => {
        if (box) {
          const cur = liveRef.current.doc
          const moved = { ...cur, ...scaleDrawn(cur, originals, origBox, box) }
          const el = containerRef.current
          const drop = handle === "move" && release ? dropTargetAt(release.clientX, release.clientY, el) : null
          if (drop && el) {
            commit(withoutDrawn(cur, selectedIds))
            drop(drawingOf(moved, selectedIds), { rect: el.getBoundingClientRect(), scale: scaleRef.current, offset: offsetRef.current })
            clear()
          } else {
            commit(moved)
          }
        }
        setPreview(null)
      },
    }, press)
  }, [liveRef, containerRef, scaleRef, offsetRef, selectedIds, lasso, beginDrag, commit, clear])

  const deleteSelected = useCallback(() => {
    if (selectedIds.size === 0) return
    commit(withoutDrawn(liveRef.current.doc, selectedIds))
    clear()
  }, [liveRef, selectedIds, clear, commit])

  const copySelected = useCallback(() => {
    const cur = liveRef.current.doc
    if (selectedIds.size === 0 || !lasso) return
    const off = COPY_OFFSET_PX / scaleRef.current
    const originals = drawingOf(cur, selectedIds)
    if (originals.strokes.length + originals.shapes.length === 0) return
    const copyIds = new Map([...selectedIds].map((id) => [id, canvasEntityId()]))
    const copyIdOf = (id: string) => copyIds.get(id)!
    commit(withDrawing(cur, {
      strokes: originals.strokes.map((s) => ({ ...s, id: copyIdOf(s.id), points: s.points.map((p) => inkPoint(p[0]! + off, p[1]! + off, p[2] ?? 0.5)) })),
      shapes: originals.shapes.map((shape) => ({ ...shape, id: copyIdOf(shape.id), x: shape.x + off, y: shape.y + off })),
      connections: originals.connections.map((connection) => ({ ...connection, id: canvasEntityId(), from: copyIdOf(connection.from), to: copyIdOf(connection.to) })),
    }))
    setSelectedIds(new Set(copyIds.values()))
    setLasso(lasso.map(([x, y]) => [x + off, y + off]))
  }, [liveRef, selectedIds, lasso, scaleRef, commit])

  /** True when the press was meant for the selection. */
  const handleKeyDown = (event: ReactKeyboardEvent): boolean => {
    const isDelete = event.key === "Delete" || event.key === "Backspace"
    if (!isDelete || selectedIds.size === 0 || !isOwnTarget(event.target) || isEditableTarget(event.target, { includeSelect: true })) return false
    event.preventDefault()
    deleteSelected()
    return true
  }

  return { selectedIds, lasso, bounds: lasso ? polyBounds(lasso) : null, preview, clear, select, startDrag, deleteSelected, copySelected, handleKeyDown }
}
