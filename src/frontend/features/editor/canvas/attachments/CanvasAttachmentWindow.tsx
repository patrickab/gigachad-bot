// An attachment window on the canvas: a card with title bar and resize grip around a PDF, document, diagram or canvas.
"use client"

import { memo, useState, type ReactNode } from "react"
import { FileType, Maximize2, Minimize2, SquarePen, X } from "lucide-react"
import { attachmentName, attachmentTraits } from "@/lib/domain/canvasAttachments"
import { CANVAS_ASPECT, type AttachmentPatch, type CanvasAttachment, type NestedCanvasAttachment } from "@/lib/domain/canvasDocument"
import type { Point } from "@/lib/domain/edgeRouting"
import { cn } from "@/lib/utils"
import { PAGE_SIDE_GAP, RENDER_WIDTH } from "@/components/content/pdf/pdfLayout"
import { LazyArchitectureWindow } from "@/features/editor/architecture/LazyArchitectureWindow"
import { CanvasResizeHandle } from "@/features/editor/canvas/CanvasResizeHandle"
import type { DragPress } from "@/features/editor/canvas/selection/useCanvasDrag"
import { EnclosingDocument, useLeaveOnceSaved } from "@/features/editor/openDocuments"
import { LazyAnnotatedPdfViewer } from "@/features/editor/pdf/LazyAnnotatedPdfViewer"
import { CanvasFailureLine, type CanvasFailure } from "../canvasFailures"
import { CanvasDocumentAttachment } from "./CanvasDocumentAttachment"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { useEventListener } from "@/hooks/useEventListener"

// A wider PDF viewer renders its pages no larger
const PDF_MAX_LAYOUT_WIDTH = RENDER_WIDTH + 2 * PAGE_SIDE_GAP
// Narrower plots are scaled down, so that legends and titles never collide
const PLOT_MIN_LAYOUT_WIDTH = 960
const TITLE_BAR_PX = 31

interface CanvasAttachmentWindowProps {
  attachment: CanvasAttachment
  /** Display name the canvas's project gives the attachment's file, if any. */
  shownName?: string
  scale: number
  offset: Point
  /** Height / width. */
  pdfAspect: number
  /** Fills the whole canvas; what is inside keeps its state. */
  full: boolean
  /** Lets the pointer through, for a screenshot drag over the window. */
  inert: boolean
  onDragStart: (mode: "move" | "resize", press: DragPress) => void
  onToggleFullscreen: () => void
  onRemove: () => void
  onPatch: (id: string, patch: AttachmentPatch) => void
  onRetitle: (title: string) => void
  failure: CanvasFailure | null
  onDismissFailure: () => void
  onPdfAspect: (id: string, aspect: number) => void
  /** What a stylus writes with on a PDF. */
  pdfPen: { color: string; width: number; highlight: boolean }
  /** A share link's visitor: what the window shows must not follow its file. */
  isGuest: boolean
  /** A prop, not an import, so editor and window stay out of an import cycle. */
  renderNestedCanvas: (attachment: NestedCanvasAttachment, name: string, hostScale: number) => ReactNode
}

export function CanvasAttachmentWindow({
  attachment: att, shownName, scale, offset, pdfAspect, full, inert,
  onDragStart, onToggleFullscreen, onRemove, onPatch, onRetitle, failure, onDismissFailure, onPdfAspect, pdfPen, isGuest, renderNestedCanvas,
}: CanvasAttachmentWindowProps) {
  const leaveOnceSaved = useLeaveOnceSaved(att.id)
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
  // Only PDFs are scaled: the others lay out at screen size so that pointer coordinates stay exact
  const screenX = att.x * scale + offset.x
  const screenY = att.y * scale + offset.y
  const contentHeight = att.height ?? att.width * CANVAS_ASPECT
  const screenW = att.width * scale
  const screenH = contentHeight * scale
  const layoutW = pdf ? Math.min(att.width * scale, PDF_MAX_LAYOUT_WIDTH) : screenW

  const commitTitle = (title: string) => {
    setEditingTitle(false)
    onRetitle(title)
  }

  return (
    <div
      // Fullscreen, the title bar belongs to the window too: a gesture on it must not move the camera, and the window with it
      data-canvas-attachment={full || undefined}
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
          onClick={(e) => { e.stopPropagation(); void leaveOnceSaved(onRemove) }}
          className="rounded p-0.5 text-ink-faint hover:text-danger transition-colors shrink-0"
        >
          <X className="h-3 w-3" />
        </button>
      </div>
      {failure && <CanvasFailureLine failure={failure} onDismiss={onDismissFailure} className="shrink-0" />}
      <div
        data-canvas-attachment
        className={cn("min-h-0", full && "flex-1")}
        style={{ height: full ? undefined : fixedSize ? screenH - TITLE_BAR_PX : layoutW * aspect }}
        onPointerDown={(e) => e.stopPropagation()}
      >
        <EnclosingDocument path={att.id}>
          <AttachmentBody attachment={att} name={name} full={full} scale={scale} pdfPen={pdfPen} isGuest={isGuest} onPatch={onPatch} onPdfAspect={onPdfAspect} renderNestedCanvas={renderNestedCanvas} />
        </EnclosingDocument>
      </div>
      {!full && <CanvasResizeHandle className="canvas-card-chrome w-4 h-4" onDragStart={startDrag} />}
    </div>
  )
}

type AttachmentBodyProps = Pick<CanvasAttachmentWindowProps, "attachment" | "full" | "scale" | "pdfPen" | "isGuest" | "onPatch" | "onPdfAspect" | "renderNestedCanvas"> & { name: string }

/** Memoized without the pan offset, so panning moves only the window around it. */
const AttachmentBody = memo(function AttachmentBody({ attachment: att, name, full, scale, pdfPen, isGuest, onPatch, onPdfAspect, renderNestedCanvas }: AttachmentBodyProps) {
  const patch = (p: AttachmentPatch) => onPatch(att.id, p)
  switch (att.kind) {
    case "architecture-graph":
      return <LazyArchitectureWindow path={att.path} maximized={full} hostScale={full ? 1 : scale} edgeStyle={att.edgeStyle} onEdgeStyleChange={(edgeStyle) => patch({ edgeStyle })} onNavigate={(path) => patch({ path })} />
    case "document": {
      const plotWidth = Math.max(att.width * scale, PLOT_MIN_LAYOUT_WIDTH)
      return (
        <CanvasDocumentAttachment
          path={att.path}
          isGuest={isGuest}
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
          isGuest={isGuest}
          clipToPages
          onPageAspect={(aspect) => onPdfAspect(att.id, aspect)}
          initialPage={att.page}
          onPageChange={(page) => patch({ page })}
        />
      )
  }
})
