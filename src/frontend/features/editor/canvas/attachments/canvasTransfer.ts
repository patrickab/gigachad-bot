// Hands a selected drawing from one mounted canvas to another, and tells a canvas which attachment windows are its own.
import type { Point } from "@/lib/domain/edgeRouting"
import type { CanvasDrawing } from "@/lib/domain/canvasDocument"
import { inkPoint } from "@/lib/drawing"

/** Where a canvas sits on screen, and its camera. */
export interface CanvasSurface { rect: { left: number; top: number }; scale: number; offset: Point }
export type DrawingDrop = (drawing: CanvasDrawing, from: CanvasSurface) => void
const canvasDropTargets = new Map<HTMLElement, DrawingDrop>()

/** Returns the unregister function. */
export function registerDropTarget(el: HTMLElement, drop: DrawingDrop): () => void {
  canvasDropTargets.set(el, drop)
  return () => { canvasDropTargets.delete(el) }
}

/** The drawing in the units of `to`, at the same place and size on screen. */
export function remapAcrossCanvases({ strokes, shapes, connections }: CanvasDrawing, from: CanvasSurface, to: CanvasSurface): CanvasDrawing {
  const ratio = from.scale / to.scale
  const mapX = (x: number) => (from.rect.left + x * from.scale + from.offset.x - to.rect.left - to.offset.x) / to.scale
  const mapY = (y: number) => (from.rect.top + y * from.scale + from.offset.y - to.rect.top - to.offset.y) / to.scale
  return {
    strokes: strokes.map((stroke) => ({
      ...stroke,
      width: stroke.width * ratio,
      points: stroke.points.map((p) => inkPoint(mapX(p[0]!), mapY(p[1]!), p[2] ?? 0.5)),
    })),
    shapes: shapes.map((shape) => ({ ...shape, x: mapX(shape.x), y: mapY(shape.y), width: shape.width * ratio, height: shape.height * ratio })),
    connections,
  }
}

/** Innermost registered surface under the point, null when that is `self`, the one dragged from. */
export function dropTargetAt(x: number, y: number, self: HTMLElement | null): DrawingDrop | null {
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
