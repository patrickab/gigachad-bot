// An attachment window on the canvas: a card with title bar and resize grip around a PDF, document, diagram or nested canvas.
// - Positioned HTML over the canvas SVG; moves and resizes run through the canvas drag, the window only shows itself lifted
"use client"

import { memo, useState, type ReactNode } from "react"
import { FileType, Maximize2, Minimize2, SquarePen, X } from "lucide-react"
import { attachmentName, attachmentTraits } from "@/lib/domain/canvasAttachments"
import { CANVAS_ASPECT, type AttachmentPatch, type CanvasAttachment, type NestedCanvasAttachment } from "@/lib/domain/canvasDocument"
import type { Point } from "@/lib/domain/edgeRouting"
import { cn } from "@/lib/utils"
import { LazyArchitectureWindow } from "@/features/editor/architecture/LazyArchitectureWindow"
import { CanvasResizeHandle } from "@/features/editor/canvas/CanvasResizeHandle"
import type { DragPress } from "@/features/editor/canvas/selection/useCanvasDrag"
import { LazyAnnotatedPdfViewer } from "@/features/editor/pdf/LazyAnnotatedPdfViewer"
import { CanvasFailureLine, type CanvasFailure } from "../canvasFailures"
import { CanvasDocumentAttachment } from "./CanvasDocumentAttachment"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { useEventListener } from "@/hooks/useEventListener"

const PDF_LAYOUT_CAP = 916 // PdfViewer caps rendering at 900px + its 8px side gaps — wider layout gains no resolution
const PLOT_MIN_LAYOUT_WIDTH = 960 // plots lay out at least this wide and scale down, so legends/titles never collide
const TITLE_BAR_PX = 31

interface CanvasAttachmentWindowProps {
  attachment: CanvasAttachment
  /** Display name the canvas's project gives the attachment's file, if any. */
  shownName?: string
  /** Effective canvas zoom and pan: the window is positioned HTML over the SVG. */
  scale: number
  offset: Point
  /** Height / width of a PDF page, until measured a fallback. */
  pdfAspect: number
  /** Blown up over the whole surface; fullscreen only restyles this wrapper so the editor inside keeps its state. */
  full: boolean
  /** Screenshot selection drags over the window, so it must not swallow the pointer. */
  inert: boolean
  onDragStart: (mode: "move" | "resize", press: DragPress) => void
  onToggleFullscreen: () => void
  onRemove: () => void
  onPatch: (id: string, patch: AttachmentPatch) => void
  onRetitle: (title: string) => void
  /** The window's own failed action, shown under its title. */
  failure: CanvasFailure | null
  onDismissFailure: () => void
  onPdfAspect: (id: string, aspect: number) => void
  /** The canvas pen or highlighter, a stylus on a PDF window writes on the PDF with it. */
  pdfPen: { color: string; width: number; highlight: boolean }
  /** Body of a canvas window, zoomed with the host. A prop, not an import, so editor and window stay out of an import cycle. */
  renderNestedCanvas: (attachment: NestedCanvasAttachment, name: string, hostScale: number) => ReactNode
}

/**
 * A live, scrollable window over the canvas for a PDF, document, architecture diagram or nested canvas. Never baked into export.
 *
 * - A borderless card lying on the canvas. Its title, buttons and resize grip show on hover or focus (always on touch screens)
 * - Picked up by its title bar or grip it lifts: a deeper shadow until the release
 */
export function CanvasAttachmentWindow({
  attachment: att, shownName, scale, offset, pdfAspect, full, inert,
  onDragStart, onToggleFullscreen, onRemove, onPatch, onRetitle, failure, onDismissFailure, onPdfAspect, pdfPen, renderNestedCanvas,
}: CanvasAttachmentWindowProps) {
  const [editingTitle, setEditingTitle] = useState(false)
  useEscapeLayer(() => setEditingTitle(false), editingTitle)
  const [liftingPointerId, setLiftingPointerId] = useState<number | null>(null)
  const lifted = liftingPointerId !== null
  const lower = (e: PointerEvent) => setLiftingPointerId((id) => id === e.pointerId ? null : id)
  useEventListener("window", "pointerup", lower)
  useEventListener("window", "pointercancel", lower)
  const startDrag = (mode: "move" | "resize", press: DragPress) => {
    setLiftingPointerId((id) => id ?? press.pointerId)
    onDragStart(mode, press)
  }
  const pdf = att.kind === "pdf"
  const fixedSize = attachmentTraits[att.kind].fixedHeight
  const aspect = pdf ? pdfAspect : CANVAS_ASPECT
  const name = attachmentName(att, shownName)
  // PDFs rasterize at a capped layout size. Interactive viewport frames
  // use their actual screen size so pointer coordinates stay exact.
  const screenX = att.x * scale + offset.x
  const screenY = att.y * scale + offset.y
  const contentHeight = att.height ?? att.width * CANVAS_ASPECT
  const screenW = att.width * scale
  const screenH = contentHeight * scale
  const layoutW = pdf ? Math.min(att.width * scale, PDF_LAYOUT_CAP) : screenW

  const commitTitle = (title: string) => {
    setEditingTitle(false)
    onRetitle(title)
  }

  return (
    <div
      // Fullscreen, the title bar belongs to the window too: a gesture on it must not move the camera, and the window with it
      data-canvas-attachment={full || undefined}
      data-canvas-full={full || undefined}
      className={cn(
        "canvas-card absolute flex flex-col overflow-hidden bg-surface transition-shadow ease-out motion-reduce:transition-none",
        full ? "z-20" : "rounded-2xl",
        lifted ? "shadow-[var(--shadow-xl),var(--inner-highlight)]" : "shadow-[var(--shadow-md),var(--inner-highlight)]",
        // Also what lies inside: the windows and notes of a nested canvas take the pointer for themselves
        inert ? "pointer-events-none [&_*]:pointer-events-none!" : "pointer-events-auto",
      )}
      style={full
        ? { inset: 0, transform: "none" }
        : fixedSize
          ? { left: screenX, top: screenY, width: screenW, height: screenH, transform: "none" }
          : { left: screenX, top: screenY, width: layoutW, transform: `scale(${screenW / layoutW})`, transformOrigin: "top left" }}
    >
      <div
        className={cn(
          "canvas-card-chrome flex items-center gap-1.5 px-2.5 py-1 select-none shrink-0",
          !full && "cursor-grab active:cursor-grabbing",
        )}
        onPointerDown={(e) => { e.stopPropagation(); if (!full) startDrag("move", e) }}
      >
        {att.kind === "canvas" ? <SquarePen className="h-3 w-3 text-ink-faint shrink-0" /> : <FileType className="h-3 w-3 text-ink-faint shrink-0" />}
        {editingTitle ? (
          <input
            autoFocus
            defaultValue={name}
            className="flex-1 min-w-0 bg-transparent text-[10px] font-medium text-ink outline-none select-text"
            onPointerDown={(e) => e.stopPropagation()}
            onBlur={(e) => commitTitle(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter") commitTitle(e.currentTarget.value) }}
          />
        ) : (
          <span
            className="flex-1 min-w-0 truncate text-[10px] font-medium text-ink-muted"
            onDoubleClick={(e) => { e.stopPropagation(); setEditingTitle(true) }}
          >
            {name}
          </span>
        )}
        <button
          aria-label={full ? `Restore ${name}` : `Expand ${name}`}
          onClick={(e) => { e.stopPropagation(); onToggleFullscreen() }}
          className="rounded p-0.5 text-ink-faint hover:text-ink transition-colors shrink-0"
        >
          {full ? <Minimize2 className="h-3 w-3" /> : <Maximize2 className="h-3 w-3" />}
        </button>
        <button aria-label="Remove attachment"
          onClick={(e) => { e.stopPropagation(); onRemove() }}
          className="rounded p-0.5 text-ink-faint hover:text-danger transition-colors shrink-0"
        >
          <X className="h-3 w-3" />
        </button>
      </div>
      {failure && <CanvasFailureLine failure={failure} onDismiss={onDismissFailure} className="shrink-0" />}
      {/* Body height: fixed-size windows subtract the title bar and shrink it for a failure, PDFs follow their measured aspect. */}
      <div
        data-canvas-attachment
        className={cn("min-h-0", full && "flex-1")}
        style={{ height: full ? undefined : fixedSize ? screenH - TITLE_BAR_PX : layoutW * aspect }}
        onPointerDown={(e) => e.stopPropagation()}
      >
        <AttachmentBody attachment={att} name={name} full={full} scale={scale} pdfPen={pdfPen} onPatch={onPatch} onPdfAspect={onPdfAspect} renderNestedCanvas={renderNestedCanvas} />
      </div>
      {!full && <CanvasResizeHandle className="canvas-card-chrome w-4 h-4" onDragStart={startDrag} />}
    </div>
  )
}

type AttachmentBodyProps = Pick<CanvasAttachmentWindowProps, "attachment" | "full" | "scale" | "pdfPen" | "onPatch" | "onPdfAspect" | "renderNestedCanvas"> & { name: string }

/** One body per kind; each sees its own fields. Memoized without the pan offset, so panning moves only the window around it. */
const AttachmentBody = memo(function AttachmentBody({ attachment: att, name, full, scale, pdfPen, onPatch, onPdfAspect, renderNestedCanvas }: AttachmentBodyProps) {
  const patch = (p: AttachmentPatch) => onPatch(att.id, p)
  switch (att.kind) {
    case "architecture-graph":
      return <LazyArchitectureWindow path={att.path} maximized={full} hostScale={full ? 1 : scale} edgeStyle={att.edgeStyle} onEdgeStyleChange={(edgeStyle) => patch({ edgeStyle })} onNavigate={(path) => patch({ path })} />
    case "document": {
      const plotWidth = Math.max(att.width * scale, PLOT_MIN_LAYOUT_WIDTH)
      return (
        <CanvasDocumentAttachment
          path={att.path}
          hostScale={full ? 1 : scale}
          plotFrame={full ? null : { width: plotWidth, scale: att.width * scale / plotWidth }}
        />
      )
    }
    case "canvas":
      return renderNestedCanvas(att, name, scale)
    case "pdf":
      return (
        <LazyAnnotatedPdfViewer
          path={att.path}
          pen={pdfPen}
          clipToPages
          onPageAspect={(aspect) => onPdfAspect(att.id, aspect)}
          initialPage={att.page}
          onPageChange={(page) => patch({ page })}
        />
      )
  }
})
