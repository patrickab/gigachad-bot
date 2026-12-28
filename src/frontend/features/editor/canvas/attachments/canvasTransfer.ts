// Hands selected ink from one mounted canvas to another, and tells a canvas which attachment windows are its own.
import type { Point } from "@/lib/domain/edgeRouting"
import { inkPoint, type StrokeData } from "@/lib/drawing"

/** Where a canvas sits on screen, and its camera. */
export interface CanvasSurface { rect: { left: number; top: number }; scale: number; offset: Point }
export type StrokeDrop = (strokes: StrokeData[], from: CanvasSurface) => void
const canvasDropTargets = new Map<HTMLElement, StrokeDrop>()

/** Returns the unregister function. */
export function registerDropTarget(el: HTMLElement, drop: StrokeDrop): () => void {
  canvasDropTargets.set(el, drop)
  return () => { canvasDropTargets.delete(el) }
}

/** The stroke in the units of `to`, at the same place and thickness on screen. */
export function remapAcrossCanvases(stroke: StrokeData, from: CanvasSurface, to: CanvasSurface): StrokeData {
  return {
    ...stroke,
    width: stroke.width * (from.scale / to.scale),
    points: stroke.points.map((p) => inkPoint(
      (from.rect.left + p[0]! * from.scale + from.offset.x - to.rect.left - to.offset.x) / to.scale,
      (from.rect.top + p[1]! * from.scale + from.offset.y - to.rect.top - to.offset.y) / to.scale,
      p[2] ?? 0.5,
    )),
  }
}

/** Innermost registered surface under the point, null when that is `self`, the one dragged from. */
export function dropTargetAt(x: number, y: number, self: HTMLElement | null): StrokeDrop | null {
  let el: Element | null = document.elementFromPoint(x, y)
  while (el) {
    const drop = canvasDropTargets.get(el as HTMLElement)
    if (drop) return el === self ? null : drop
    el = el.parentElement
  }
  return null
}

/** Whether `target` lies in an attachment window on the canvas `el`, not in one that `el` itself lies in. */
export function isInOwnAttachment(target: EventTarget | null, el: HTMLElement): boolean {
  const att = (target as Element | null)?.closest?.("[data-canvas-attachment]")
  return !!att && el.contains(att)
}
