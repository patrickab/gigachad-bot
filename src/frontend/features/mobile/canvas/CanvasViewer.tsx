// The phone's read-only canvas, panned with one finger and zoomed with two. Attached files show as tiles that open them.
"use client"

import Link from "next/link"
import { memo, useLayoutEffect, useRef, useState } from "react"
import { FileText, FileType, Network, Shapes, type LucideIcon } from "lucide-react"
import { fileViewerRawUrl } from "@/lib/client"
import { FALLBACK_ASPECT, type AttachmentKind, type CanvasAttachment, type CanvasDocument, type CanvasFrame, type CanvasText } from "@/lib/domain/canvasDocument"
import { attachmentName, attachmentTraits } from "@/lib/domain/canvasAttachments"
import type { OffsetCamera } from "@/lib/domain/viewport"
import { inkColor, splitHighlights, strokePath, type StrokeData } from "@/lib/drawing"
import { baseName } from "@/lib/paths"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import "@/components/content/markdown/MarkdownRenderer"
import { frameFontSize, MissingFile, useLoadFailure } from "@/components/content/MissingFile"
import { canvasHref, fileHref, type MobileFileKind } from "../routes"
import { ConnectionDrawing, ShapeDrawing, useConnectionLines, useDiagramTextMeasure } from "@/components/diagram/DiagramShapes"
import { DEVICE_SETTINGS, useDeviceSetting } from "@/lib/settings/deviceSettings"
import { attachmentHeight, contentBounds } from "@/lib/domain/canvasBounds"
import { clampScale, fitCamera } from "./canvasGeometry"
import { useTouchCamera } from "./useTouchCamera"

const FILE_KIND: Partial<Record<AttachmentKind, MobileFileKind>> = {
  document: "document",
  pdf: "pdf",
  "architecture-graph": "architecture",
}

const KIND_ICON: Record<AttachmentKind, LucideIcon> = {
  document: FileText,
  pdf: FileType,
  "architecture-graph": Network,
  canvas: Shapes,
}

/** Where tapping an attachment tile leads, null for an inline nested canvas, which has no file. */
function attachmentHref(attachment: CanvasAttachment, canvasKey: string): string | null {
  if (!attachment.path) return null
  const fileKind = FILE_KIND[attachment.kind]
  return fileKind ? fileHref(fileKind, attachment.path, canvasHref(canvasKey)) : canvasHref(attachment.path)
}

export function CanvasViewer({ canvasKey, document }: { canvasKey: string; document: CanvasDocument }) {
  const surfaceRef = useRef<HTMLDivElement>(null)
  const [camera, setCamera] = useState<OffsetCamera | null>(null)
  const gesture = useTouchCamera(surfaceRef, { camera, setCamera, clampScale })

  useLayoutEffect(() => {
    if (camera || !surfaceRef.current) return
    const { width, height } = surfaceRef.current.getBoundingClientRect()
    setCamera(fitCamera(contentBounds(document), width, height))
  }, [document, camera])

  return (
    <div ref={surfaceRef} className="relative h-full w-full touch-none select-none overflow-hidden" {...gesture}>
      {camera && (
        <div
          className="absolute left-0 top-0 origin-top-left"
          style={{ transform: `translate(${camera.x}px, ${camera.y}px) scale(${camera.scale})` }}
        >
          <CanvasContent canvasKey={canvasKey} document={document} />
        </div>
      )}
    </div>
  )
}

const CanvasContent = memo(function CanvasContent({ canvasKey, document }: { canvasKey: string; document: CanvasDocument }) {
  return (
    <>
      {document.frames.map((frame) => <FrameView key={frame.id} frame={frame} />)}
      <DiagramView document={document} />
      <StrokeLayer strokes={document.strokes} />
      {document.attachments.map((attachment) => <AttachmentTile key={attachment.id} canvasKey={canvasKey} attachment={attachment} />)}
      {document.texts.map((note) => <TextNote key={note.id} note={note} />)}
    </>
  )
})

function DiagramView({ document: { shapes, connections } }: { document: CanvasDocument }) {
  const [look] = useDeviceSetting(DEVICE_SETTINGS.drawingLook)
  const measure = useDiagramTextMeasure(look)
  const lines = useConnectionLines(shapes, connections)
  return (
    <svg className="pointer-events-none absolute left-0 top-0 overflow-visible" width={1} height={1}>
      {connections.map((connection) => {
        const line = lines.get(connection.id)
        return line && <ConnectionDrawing key={connection.id} connection={connection} line={line} look={look} measure={measure} />
      })}
      {shapes.map((shape) => <ShapeDrawing key={shape.id} shape={shape} look={look} measure={measure} />)}
    </svg>
  )
}

function FrameView({ frame }: { frame: CanvasFrame }) {
  const position = { left: frame.x, top: frame.y, width: frame.width }
  const image = useLoadFailure(frame.path)
  if (frame.path && image.hasFailed) {
    return (
      <div className="pointer-events-none absolute overflow-hidden rounded-md border border-divider bg-surface-elevated" style={{ ...position, height: frame.width * FALLBACK_ASPECT }}>
        <MissingFile name={baseName(frame.path)} fontSize={frameFontSize(frame.width)} className="flex h-full" />
      </div>
    )
  }
  if (frame.kind === "image" && frame.path) {
    // eslint-disable-next-line @next/next/no-img-element -- dynamic backend file URL, not optimizable by next/image
    return <img src={fileViewerRawUrl(frame.path)} alt="" draggable={false} onError={image.onError} className="pointer-events-none absolute max-w-none rounded-md" style={position} />
  }
  return <div className="pointer-events-none absolute aspect-[794/1123] rounded-md border border-divider bg-surface-elevated" style={position} />
}

// Highlights share one translucent group under the pen ink, as on the desktop canvas
function StrokeLayer({ strokes }: { strokes: StrokeData[] }) {
  const { highlights, pen } = splitHighlights(strokes)
  const paths = (layer: StrokeData[]) => layer.map((stroke) => {
    const outline = strokePath(stroke)
    return outline ? <path key={stroke.id} d={outline} fill={inkColor(stroke.color)} /> : null
  })
  return (
    <svg className="pointer-events-none absolute left-0 top-0 overflow-visible" width={1} height={1}>
      <g className="ink-highlight">{paths(highlights)}</g>
      {paths(pen)}
    </svg>
  )
}

function AttachmentTile({ canvasKey, attachment }: { canvasKey: string; attachment: CanvasAttachment }) {
  const Icon = KIND_ICON[attachment.kind]
  const href = attachmentHref(attachment, canvasKey)
  // Labels scale with the window, so a tile reads the same at any zoom that shows it whole
  const labelSize = Math.max(attachment.width / 16, 12)
  const style = { left: attachment.x, top: attachment.y, width: attachment.width, height: attachmentHeight(attachment), fontSize: labelSize }
  const body = (
    <>
      <Icon className="shrink-0 text-ink-subtle" style={{ width: labelSize * 2, height: labelSize * 2 }} aria-hidden="true" />
      <span className="text-ink-faint">{attachmentTraits[attachment.kind].name}</span>
      <span className="max-w-full truncate px-[0.5em] font-medium">{attachmentName(attachment)}</span>
    </>
  )
  const className = "absolute flex flex-col items-center justify-center gap-[0.3em] rounded-md border border-divider bg-surface text-ink"
  if (!href) return <div className={className} style={style}>{body}</div>
  return <Link href={href} className={`${className} active:bg-hover`} style={style}>{body}</Link>
}

function TextNote({ note }: { note: CanvasText }) {
  const style = { left: note.x, top: note.y, width: note.width, height: note.height }
  return (
    <div className="pointer-events-none absolute overflow-hidden px-1 py-0.5" style={style}>
      <LaTeXMarkdown content={note.text} style={{ fontSize: note.size, color: inkColor(note.color) }} />
    </div>
  )
}
