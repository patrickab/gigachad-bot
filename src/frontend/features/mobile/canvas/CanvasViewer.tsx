// The phone's read-only canvas (`/m/canvas`): the whole document full screen, panned with one finger, zoomed with two.
// - Draws strokes and highlights, page and image frames, text notes, and each attachment window as a tile with its kind and name;
//   a document, PDF or architecture tile opens its file view, a nested canvas with a file opens that canvas
// - An image frame that does not load shows the shared missing state (`MissingFile`)
// - The camera is one CSS transform over a memoised content layer, so a pan frame re-renders no content
// - A pan takes pointer capture only once the finger has moved, so a tap still reaches a tile; a click right after a pan
//   is swallowed so a pan ending on a tile does not open it
// - No drawing: the desktop editor owns every edit
"use client"

import Link from "next/link"
import { memo, useLayoutEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react"
import { FileText, FileType, Network, Shapes, type LucideIcon } from "lucide-react"
import { fileViewerRawUrl } from "@/lib/client"
import { FALLBACK_ASPECT, type AttachmentKind, type CanvasAttachment, type CanvasDocument, type CanvasFrame, type CanvasText } from "@/lib/domain/canvasDocument"
import { attachmentName, attachmentTraits } from "@/lib/domain/canvasAttachments"
import { inkColor, splitHighlights, strokePath, type StrokeData } from "@/lib/drawing"
import { baseName } from "@/lib/paths"
import { useTwoFingerGesture } from "@/hooks/useTwoFingerGesture"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import "@/components/content/markdown/MarkdownRenderer"
import { frameFontSize, MissingFile, useLoadFailure } from "@/components/content/MissingFile"
import { canvasHref, fileHref, type MobileFileKind } from "../routes"
import { attachmentHeight, contentBounds, fitCamera, pinchCamera, type Camera } from "./canvasGeometry"

const PAN_THRESHOLD_PX = 8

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

interface Pan { pointerId: number; startX: number; startY: number; camera: Camera; isMoving: boolean }

/** One canvas, read-only, fitted to the screen on first show. */
export function CanvasViewer({ canvasKey, document }: { canvasKey: string; document: CanvasDocument }) {
  const surfaceRef = useRef<HTMLDivElement>(null)
  const [camera, setCamera] = useState<Camera | null>(null)
  const cameraRef = useRef(camera)
  useLayoutEffect(() => {
    cameraRef.current = camera
  })
  const panRef = useRef<Pan | null>(null)
  const touchIds = useRef(new Set<number>())
  const wasPanned = useRef(false)

  useLayoutEffect(() => {
    if (cameraRef.current || !surfaceRef.current) return
    const { width, height } = surfaceRef.current.getBoundingClientRect()
    setCamera(fitCamera(contentBounds(document), width, height))
  }, [document])

  useTwoFingerGesture(surfaceRef, {
    begin: () => {
      panRef.current = null
      wasPanned.current = true
      return cameraRef.current
    },
    update: (start, frame) => { if (start) setCamera(pinchCamera(start, frame)) },
  })

  const startPan = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.pointerType === "touch") touchIds.current.add(event.pointerId)
    wasPanned.current = false
    const isSingleFinger = touchIds.current.size <= 1
    panRef.current = camera && event.isPrimary && isSingleFinger
      ? { pointerId: event.pointerId, startX: event.clientX, startY: event.clientY, camera, isMoving: false }
      : null
  }

  const movePan = (event: ReactPointerEvent<HTMLDivElement>) => {
    const pan = panRef.current
    if (!pan || pan.pointerId !== event.pointerId) return
    const deltaX = event.clientX - pan.startX
    const deltaY = event.clientY - pan.startY
    if (!pan.isMoving && Math.hypot(deltaX, deltaY) < PAN_THRESHOLD_PX) return
    if (!pan.isMoving) {
      pan.isMoving = true
      wasPanned.current = true
      event.currentTarget.setPointerCapture(event.pointerId)
    }
    setCamera({ ...pan.camera, x: pan.camera.x + deltaX, y: pan.camera.y + deltaY })
  }

  const endPointer = (event: ReactPointerEvent<HTMLDivElement>) => {
    touchIds.current.delete(event.pointerId)
    if (panRef.current?.pointerId === event.pointerId) panRef.current = null
  }

  return (
    <div
      ref={surfaceRef}
      className="relative h-full w-full touch-none select-none overflow-hidden"
      onPointerDown={startPan}
      onPointerMove={movePan}
      onPointerUp={endPointer}
      onPointerCancel={endPointer}
      onClickCapture={(event) => {
        if (!wasPanned.current) return
        event.preventDefault()
        event.stopPropagation()
      }}
    >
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

/** Everything on the canvas in canvas units: frames under the ink, then attachments and text notes above it. */
const CanvasContent = memo(function CanvasContent({ canvasKey, document }: { canvasKey: string; document: CanvasDocument }) {
  return (
    <>
      {document.frames.map((frame) => <FrameView key={frame.id} frame={frame} />)}
      <StrokeLayer strokes={document.strokes} />
      {document.attachments.map((attachment) => <AttachmentTile key={attachment.id} canvasKey={canvasKey} attachment={attachment} />)}
      {document.texts.map((note) => <TextNote key={note.id} note={note} />)}
    </>
  )
})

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

/** Highlights share one translucent group under the pen ink, as on the desktop canvas. */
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
