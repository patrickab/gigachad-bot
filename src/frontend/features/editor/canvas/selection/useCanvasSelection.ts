// The ink selection of one canvas: lasso picking, move, scale, copy, delete and strokes dropped from another canvas.
"use client"

import { useCallback, useEffect, useState, type RefObject } from "react"
import { canvasEntityId, type CanvasDocument } from "@/lib/domain/canvasDocument"
import type { Point } from "@/lib/domain/edgeRouting"
import { polyBounds, resizeBox, scalePoly, scaleStroke, strokesInLasso, type Poly, type SelBox } from "@/features/editor/canvas/selection/canvasSelection"
import { dropTargetAt, registerDropTarget, remapAcrossCanvases, type StrokeDrop } from "@/features/editor/canvas/attachments/canvasTransfer"
import { inkPoint, type StrokeData } from "@/lib/drawing"
import type { DragPress, DragSession } from "./useCanvasDrag"

const COPY_OFFSET_PX = 24 // screen px between a copy and its original

interface CanvasSelectionOptions {
  liveRef: { readonly current: { doc: CanvasDocument } }
  containerRef: RefObject<HTMLDivElement | null>
  scaleRef: { readonly current: number }
  offsetRef: { readonly current: Point }
  commit: (next: CanvasDocument) => void
  beginDrag: (session: DragSession, press: DragPress) => void
}

/** A drag only previews the strokes: the document is written on release or cancel. */
export function useCanvasSelection({ liveRef, containerRef, scaleRef, offsetRef, commit, beginDrag }: CanvasSelectionOptions) {
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set())
  const [lasso, setLasso] = useState<Poly | null>(null)
  const [preview, setPreview] = useState<StrokeData[] | null>(null)

  const clear = useCallback(() => {
    setSelectedIds((prev) => (prev.size === 0 ? prev : new Set()))
    setLasso(null)
  }, [])

  const dropStrokes = useCallback<StrokeDrop>((incoming, from) => {
    const el = containerRef.current
    if (!el) return
    const to = { rect: el.getBoundingClientRect(), scale: scaleRef.current, offset: offsetRef.current }
    const cur = liveRef.current.doc
    commit({ ...cur, strokes: [...cur.strokes, ...incoming.map((s) => remapAcrossCanvases(s, from, to))] })
  }, [containerRef, scaleRef, offsetRef, liveRef, commit])

  useEffect(() => {
    const el = containerRef.current
    return el ? registerDropTarget(el, dropStrokes) : undefined
  }, [containerRef, dropStrokes])

  /** A lasso too short to enclose anything leaves the selection alone. */
  const select = useCallback((points: Poly) => {
    if (points.length < 3) return
    const picked = strokesInLasso(liveRef.current.doc.strokes, points)
    setSelectedIds(picked)
    setLasso(picked.size > 0 ? points : null)
  }, [liveRef])

  // Every step maps from the originals: repeated relative deltas would drift
  const startDrag = useCallback((handle: "move" | "resize", press: DragPress) => {
    const originals = new Map<string, number[][]>()
    for (const s of liveRef.current.doc.strokes) {
      if (selectedIds.has(s.id)) originals.set(s.id, s.points.map((p) => [...p]))
    }
    const origBox = lasso && polyBounds(lasso)
    if (originals.size === 0 || !lasso || !origBox) return
    const origLasso = lasso.map((p) => [...p] as [number, number])
    let box: SelBox | null = null
    beginDrag({
      move: (dx, dy) => {
        const next = handle === "move" ? { ...origBox, x: origBox.x + dx, y: origBox.y + dy } : resizeBox(origBox, dx, dy)
        box = next
        // Writing the document here would re-serialize the whole canvas on every pointermove
        setPreview(liveRef.current.doc.strokes.flatMap((stroke) => {
          const orig = originals.get(stroke.id)
          return orig ? [scaleStroke(stroke, orig, origBox, next)] : []
        }))
        setLasso(scalePoly(origLasso, origBox, next))
      },
      end: (release) => {
        if (box) {
          const final = box
          const cur = liveRef.current.doc
          const moved = cur.strokes.map((stroke) => {
            const orig = originals.get(stroke.id)
            return orig ? scaleStroke(stroke, orig, origBox, final) : stroke
          })
          const el = containerRef.current
          const drop = handle === "move" && release ? dropTargetAt(release.clientX, release.clientY, el) : null
          if (drop && el) {
            commit({ ...cur, strokes: moved.filter((stroke) => !originals.has(stroke.id)) })
            drop(moved.filter((stroke) => originals.has(stroke.id)), { rect: el.getBoundingClientRect(), scale: scaleRef.current, offset: offsetRef.current })
            clear()
          } else {
            commit({ ...cur, strokes: moved })
          }
        }
        setPreview(null)
      },
    }, press)
  }, [liveRef, containerRef, scaleRef, offsetRef, selectedIds, lasso, beginDrag, commit, clear])

  const deleteSelected = useCallback(() => {
    if (selectedIds.size === 0) return
    const cur = liveRef.current.doc
    commit({ ...cur, strokes: cur.strokes.filter((s) => !selectedIds.has(s.id)) })
    clear()
  }, [liveRef, selectedIds, clear, commit])

  const copySelected = useCallback(() => {
    const cur = liveRef.current.doc
    if (selectedIds.size === 0 || !lasso) return
    const off = COPY_OFFSET_PX / scaleRef.current
    const copies = cur.strokes
      .filter((s) => selectedIds.has(s.id))
      .map((s) => ({ ...s, id: canvasEntityId(), points: s.points.map((p) => inkPoint(p[0]! + off, p[1]! + off, p[2] ?? 0.5)) }))
    if (copies.length === 0) return
    commit({ ...cur, strokes: [...cur.strokes, ...copies] })
    setSelectedIds(new Set(copies.map((s) => s.id)))
    setLasso(lasso.map(([x, y]) => [x + off, y + off]))
  }, [liveRef, selectedIds, lasso, scaleRef, commit])

  return { selectedIds, lasso, bounds: lasso ? polyBounds(lasso) : null, preview, clear, select, startDrag, deleteSelected, copySelected }
}
