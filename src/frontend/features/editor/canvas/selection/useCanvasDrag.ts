// Pointer drags on the canvas: moves and resizes of frames, windows and text notes, and drags of the ink selection.
"use client"

import { useCallback, useRef } from "react"
import { useEventListener } from "@/hooks/useEventListener"
import { attachmentTraits } from "@/lib/domain/canvasAttachments"
import type { CanvasDocument } from "@/lib/domain/canvasDocument"

type DragTarget = "frames" | "attachments" | "texts"
type DragMode = "move" | "resize"
type DragPatch = { x?: number; y?: number; width?: number; height?: number }

/** The press that starts a drag. */
export type DragPress = Pick<PointerEvent, "pointerId" | "clientX" | "clientY">

/** One pointer drag: `move` gets the travel since the press in canvas units, `end` the release, or null on a cancel. */
export interface DragSession {
  move: (dx: number, dy: number) => void
  end?: (release: PointerEvent | null) => void
}

const MIN_WIDTH: Record<DragTarget, number> = { frames: 120, attachments: 200, texts: 80 }
const MIN_HEIGHT: Record<"attachments" | "texts", number> = { attachments: 180, texts: 40 }

const withPatch = <T extends { id: string }>(items: T[], id: string, patch: DragPatch): T[] => items.map((item) => item.id === id ? { ...item, ...patch } : item)

function patchEntity(doc: CanvasDocument, target: DragTarget, id: string, patch: DragPatch): CanvasDocument {
  switch (target) {
    case "frames": return { ...doc, frames: withPatch(doc.frames, id, patch) }
    case "attachments": return { ...doc, attachments: withPatch(doc.attachments, id, patch) }
    case "texts": return { ...doc, texts: withPatch(doc.texts, id, patch) }
  }
}

interface CanvasDragOptions {
  liveRef: { readonly current: { doc: CanvasDocument } }
  scaleRef: { readonly current: number }
  snapshotOnce: () => void
  applyChange: (next: CanvasDocument) => void
  endGesture: () => void
}

/**
 * One drag at a time follows the pointer that pressed it until its release or cancel; other pointers' presses are ignored.
 * A move or resize by `startDrag` is one undo step.
 */
export function useCanvasDrag({ liveRef, scaleRef, snapshotOnce, applyChange, endGesture }: CanvasDragOptions) {
  const sessionRef = useRef<{ session: DragSession; press: DragPress } | null>(null)

  const beginDrag = useCallback((session: DragSession, { pointerId, clientX, clientY }: DragPress) => {
    const isHeldByAnotherPointer = sessionRef.current !== null && sessionRef.current.press.pointerId !== pointerId
    if (isHeldByAnotherPointer) return
    sessionRef.current = { session, press: { pointerId, clientX, clientY } }
  }, [])

  const startDrag = useCallback((target: DragTarget, id: string, mode: DragMode, press: DragPress) => {
    const doc = liveRef.current.doc
    const item = doc[target].find((entity) => entity.id === id)
    if (!item) return
    const origH = "height" in item ? (item.height ?? 0) : 0
    const growsHeight = target === "texts" || (target === "attachments" && doc.attachments.some((a) => a.id === id && attachmentTraits[a.kind].fixedHeight))
    const resize = (dx: number, dy: number): DragPatch => {
      const width = Math.max(MIN_WIDTH[target], item.width + dx)
      return growsHeight ? { width, height: Math.max(MIN_HEIGHT[target], origH + dy) } : { width }
    }
    beginDrag({
      move: (dx, dy) => {
        snapshotOnce()
        applyChange(patchEntity(liveRef.current.doc, target, id, mode === "move" ? { x: item.x + dx, y: item.y + dy } : resize(dx, dy)))
      },
    }, press)
  }, [liveRef, beginDrag, snapshotOnce, applyChange])

  useEventListener("window", "pointermove", (e) => {
    const active = sessionRef.current
    if (!active || active.press.pointerId !== e.pointerId) return
    const dx = (e.clientX - active.press.clientX) / scaleRef.current
    const dy = (e.clientY - active.press.clientY) / scaleRef.current
    if (dx === 0 && dy === 0) return
    active.session.move(dx, dy)
  })
  const endDrag = (e: PointerEvent) => {
    const active = sessionRef.current
    if (!active || active.press.pointerId !== e.pointerId) return
    sessionRef.current = null
    active.session.end?.(e.type === "pointercancel" ? null : e)
    // Only here: a click inside an edited text note must leave its typing gesture open
    endGesture()
  }
  useEventListener("window", "pointerup", endDrag)
  useEventListener("window", "pointercancel", endDrag)

  return { beginDrag, startDrag }
}
