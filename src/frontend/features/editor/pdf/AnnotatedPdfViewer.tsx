// PDF viewer with ink and highlighter annotations, shared by every copy of the PDF, and the annotated PDF download.
// It follows the file, keeping zoom and scroll position. Annotations that do not load leave the plain PDF and a notice with Retry.
"use client"

import { memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type ComponentProps, type ReactNode, type RefObject } from "react"
import { Download } from "lucide-react"
import { IconButton } from "@/components/ui/IconButton"
import { PdfViewer } from "@/components/content/PdfViewer"
import { useTabActive } from "@/contexts/TabContext"
import { SEPARATOR, UndoRedoButtons } from "@/components/ui/ToolbarButtons"
import { InkTools, useInkSettings } from "@/features/editor/canvas/ink/InkTools"
import { LoadFailure } from "@/components/ui/DocumentLoadState"
import { InTopBar, useHasTopBarSlot } from "@/components/ui/top-bar/TopBarSlots"
import { ERASER_RADIUS_PX, appendPointerSamples, finishStroke, newStroke, pointerInkRole, pointerSample, strokesAfterErase } from "@/features/editor/canvas/ink/canvasInk"
import { useCanvasHistory } from "@/features/editor/canvas/useCanvasHistory"
import { useCollaborativeCanvas } from "@/features/editor/canvas/useCollaborativeCanvas"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { useFollowFiles } from "@/hooks/useFollowFiles"
import { useLoaded } from "@/hooks/useLoaded"
import { useUndoRedoKeys } from "@/hooks/useUndoRedoKeys"
import { canvasEndpoint, fetchBytes, openPdfAnnotations, fileViewerRawUrl } from "@/lib/client"
import { saveBlob } from "@/lib/download"
import { emptyCanvasDoc } from "@/lib/domain/canvasDocument"
import { DEFAULT_PEN_COLOR, inkOutlinePath, splitHighlights, strokePath, type StrokeData } from "@/lib/drawing"
import { cn } from "@/lib/utils"
import { PAGE_UNITS, annotatedFileName, pageAt, strokesByPage, toPagePoint, type PageBox } from "./pdfInk"
import { interactionPainted } from "@/lib/perf"
import "./pdfInk.css"

const EMPTY_DOC = emptyCanvasDoc()

type HostPen = { color: string; width: number; highlight: boolean }

type ViewerProps = Omit<ComponentProps<typeof PdfViewer>, "url" | "documentKey" | "renderPageOverlay" | "onScrollerChange" | "onPageRenderSettled">

type PageOverlay = (page: number, pageWidth: number) => ReactNode

interface AnnotatedPdfViewerProps extends ViewerProps {
  path: string
  /** What a stylus writes with while no tool of the viewer is selected, e.g. the host canvas's pen. */
  pen?: HostPen
  /** Show and accept ink on the pages only, margin notes stay hidden. */
  clipToPages?: boolean
  /** A share link's visitor may neither follow the file nor read annotations: the PDF stays as opened, without a notice. */
  isGuest?: boolean
}

/** What a lookup of a PDF's annotation key answered, `key` null when it failed. */
interface KeyLookup {
  path: string
  key: string | null
  answeredAt: number
}

/**
 * The annotation key of the file's content, looked up again on each report of the file unless `isGuest`.
 *
 * - The key names the content, so `version` rises only when a lookup answers another one, or fails after the first
 * - The last key stays until the next lookup settles
 */
function useFollowedContent(path: string, isGuest: boolean) {
  const [reportCount, setReportCount] = useState(0)
  useFollowFiles(isGuest ? [] : [path], () => setReportCount((count) => count + 1))

  const lookUp = useCallback(async (): Promise<KeyLookup> => {
    const key = await openPdfAnnotations(path).catch(() => null)
    return { path, key, answeredAt: Date.now() }
  }, [path])
  const { value, reload } = useLoaded(reportCount, lookUp)
  const [latest, setLatest] = useState<{ lookup: KeyLookup; version: number } | null>(null)
  const previous = latest?.lookup.path === path ? latest : null
  if (value && value !== latest?.lookup) {
    const hasNewContent = previous !== null && (value.key === null || value.key !== previous.lookup.key)
    setLatest({ lookup: value, version: hasNewContent ? value.answeredAt : previous?.version ?? 0 })
  }
  // No key after a failure: ink drawn on changed content would be stored with the old one
  return { version: previous?.version ?? 0, canvasKey: previous?.lookup.key ?? null, hasFailed: value?.key === null, retry: reload }
}

export function AnnotatedPdfViewer({ path, pen, clipToPages = false, isGuest = false, ...viewerProps }: AnnotatedPdfViewerProps) {
  const [scroller, setScroller] = useState<HTMLDivElement | null>(null)
  const [renderPageOverlay, setRenderPageOverlay] = useState<PageOverlay | undefined>(undefined)
  const publishPageOverlay = useCallback((render: PageOverlay | undefined) => setRenderPageOverlay(() => render), [])

  // The PDF does not wait for the annotation key
  const { version, canvasKey, hasFailed, retry } = useFollowedContent(path, isGuest)
  const { topInset = 0 } = viewerProps
  return (
    <div className="relative h-full">
      <PdfViewer key={path} url={fileViewerRawUrl(path, version)} {...viewerProps} documentKey={path} renderPageOverlay={renderPageOverlay} onScrollerChange={setScroller}
        onPageRenderSettled={() => interactionPainted("open_file", "shown", { key: path })} />
      {/* Keyed: undo must not bring one content's ink into another's */}
      {canvasKey && <PdfInk key={canvasKey} path={path} canvasKey={canvasKey} scroller={scroller} pen={pen} clipToPages={clipToPages} topInset={topInset} onPageOverlay={publishPageOverlay} />}
      {hasFailed && !isGuest && <AnnotationsNotice topInset={topInset} onRetry={retry} />}
    </div>
  )
}

/** Lies over the pages, as a canvas window has no top bar. */
function AnnotationsNotice({ topInset, onRetry }: { topInset: number; onRetry: () => void }) {
  return (
    <div style={{ top: topInset }} className="absolute left-1/2 z-10 mt-2 -translate-x-1/2 rounded-md bg-surface px-3 py-1 shadow-[var(--shadow-md)]">
      <LoadFailure size="fill" message="Could not load the annotations" onRetry={onRetry} />
    </div>
  )
}

type Gesture =
  | { kind: "draw"; pointerId: number; pageNumber: number; points: number[][]; highlight: boolean; color: string; width: number }
  | { kind: "erase"; pointerId: number }

type LiveStroke = { page: number; highlight: boolean; color: string }

// Memoized: publishing the overlay re-renders the host, which must not re-render this with it
const PdfInk = memo(function PdfInk({ path, canvasKey, scroller, pen, clipToPages, topInset, onPageOverlay }: {
  path: string
  canvasKey: string
  scroller: HTMLDivElement | null
  pen?: HostPen
  clipToPages: boolean
  topInset: number
  onPageOverlay: (render: PageOverlay | undefined) => void
}) {
  const active = useTabActive()
  const { document, replace, status, retry } = useCollaborativeCanvas(canvasEndpoint(canvasKey))
  const doc = document ?? EMPTY_DOC
  const { liveRef, applyChange, commit, snapshotOnce, endGesture, undo, redo, canUndo, canRedo } = useCanvasHistory(doc, replace)
  const loaded = document !== null

  const ink = useInkSettings()
  const [live, setLive] = useState<LiveStroke | null>(null)
  const livePathRef = useRef<SVGPathElement>(null)

  const pages = useMemo(() => strokesByPage(doc.strokes), [doc.strokes])

  // Pointer handlers read the latest settings without re-binding mid-stroke
  const settingsRef = useRef({ ink, pen, loaded })
  useLayoutEffect(() => { settingsRef.current = { ink, pen, loaded } })

  useEffect(() => {
    if (!scroller) return
    let gesture: Gesture | null = null

    // Without the pages of a changed file, which load hidden and inert beside the shown ones
    const pageBoxes = (): PageBox[] => Array.from(scroller.querySelectorAll<HTMLElement>("[data-page-number]"))
      .filter((element) => !element.closest("[inert]"))
      .map((element) => ({ page: Number(element.dataset.pageNumber), rect: element.getBoundingClientRect() }))

    // Looked up anew each time: a page moves under a held pointer (wheel scroll), and a changed file replaces its element
    const pageRect = (pageNumber: number) => pageBoxes().find(({ page }) => page === pageNumber)?.rect

    const redrawLive = (current: Extract<Gesture, { kind: "draw" }>) => {
      livePathRef.current?.setAttribute("d", inkOutlinePath(current.points, current.width, current.highlight))
    }

    const eraseAt = (clientX: number, clientY: number) => {
      const current = liveRef.current.doc
      const rects = new Map(pageBoxes().map(({ page, rect }) => [page, rect]))
      let changed = false
      const kept: StrokeData[] = []
      for (const [page, pageStrokes] of strokesByPage(current.strokes)) {
        const rect = page === undefined ? undefined : rects.get(page)
        const outsidePage = !rect || (clipToPages && (clientX < rect.left || clientX > rect.right || clientY < rect.top || clientY > rect.bottom))
        if (outsidePage) { kept.push(...pageStrokes); continue }
        const [x, y] = toPagePoint(rect, clientX, clientY)
        const survivors = strokesAfterErase(pageStrokes, x, y, ERASER_RADIUS_PX * PAGE_UNITS / rect.width)
        if (survivors.length !== pageStrokes.length) changed = true
        kept.push(...survivors)
      }
      if (!changed) return
      snapshotOnce()
      applyChange({ ...current, strokes: kept })
    }

    const gestureKind = (event: PointerEvent): "draw" | "erase" | null => {
      const { ink: { tool: selected }, loaded: ready } = settingsRef.current
      return ready ? pointerInkRole(event, selected) : null
    }

    const onPointerDown = (event: PointerEvent) => {
      const kind = gestureKind(event)
      if (!kind || gesture) return
      if (kind === "erase") {
        gesture = { kind, pointerId: event.pointerId }
        eraseAt(event.clientX, event.clientY)
      } else {
        const target = pageAt(pageBoxes(), event.clientX, event.clientY, clipToPages)
        if (!target) return
        const { ink: settings, pen: hostPen } = settingsRef.current
        const host = !settings.tool ? hostPen : undefined
        const highlight = host ? host.highlight : settings.highlighting
        const color = host ? host.color : settings.color
        const width = host ? host.width : settings.width
        gesture = { kind, pointerId: event.pointerId, pageNumber: target.page, points: [pointerSample(event, (x, y) => toPagePoint(target.rect, x, y))], highlight, color, width }
        setLive({ page: target.page, highlight, color })
      }
      // No text selection, no focus change, no native scroll for this pointer.
      event.preventDefault()
      event.stopPropagation()
      scroller.setPointerCapture(event.pointerId)
    }

    const onPointerMove = (event: PointerEvent) => {
      if (!gesture || event.pointerId !== gesture.pointerId) return
      if (gesture.kind === "erase") { eraseAt(event.clientX, event.clientY); return }
      const rect = pageRect(gesture.pageNumber)
      if (!rect) return
      appendPointerSamples(gesture.points, event, (x, y) => toPagePoint(rect, x, y))
      redrawLive(gesture)
    }

    const onPointerEnd = (event: PointerEvent) => {
      if (!gesture || event.pointerId !== gesture.pointerId) return
      const finished = gesture
      gesture = null
      if (scroller.hasPointerCapture(event.pointerId)) scroller.releasePointerCapture(event.pointerId)
      if (finished.kind === "erase") { endGesture(); return }
      // pointercancel carries no usable final position, the last move sample is the end.
      const rect = pageRect(finished.pageNumber)
      const points = rect && finishStroke(finished.points, event, (x, y) => toPagePoint(rect, x, y))
      setLive(null)
      if (!points) return
      const stroke: StrokeData = { ...newStroke(points, finished), page: finished.pageNumber }
      const current = liveRef.current.doc
      commit({ ...current, strokes: [...current.strokes, stroke] })
    }

    // A hovering stylus disables native panning, so its strokes never scroll the page. Fingers scroll again once it leaves.
    const onPointerOver = (event: PointerEvent) => { if (event.pointerType === "pen") scroller.style.touchAction = "none" }
    const onPointerLeave = (event: PointerEvent) => { if (event.pointerType === "pen" && !gesture) scroller.style.touchAction = "" }

    const listeners = [["pointerdown", onPointerDown], ["pointermove", onPointerMove], ["pointerup", onPointerEnd], ["pointercancel", onPointerEnd], ["lostpointercapture", onPointerEnd], ["pointerover", onPointerOver], ["pointerleave", onPointerLeave]] as const
    for (const [type, listener] of listeners) scroller.addEventListener(type, listener)
    return () => {
      for (const [type, listener] of listeners) scroller.removeEventListener(type, listener)
      scroller.style.touchAction = ""
    }
  }, [scroller, clipToPages, liveRef, applyChange, commit, snapshotOnce, endGesture])

  const tool = ink.tool
  useEffect(() => {
    if (!scroller || !tool) return
    scroller.classList.add("cursor-crosshair")
    return () => scroller.classList.remove("cursor-crosshair")
  }, [scroller, tool])

  const hasToolbar = useHasTopBarSlot("pdf")
  useEscapeLayer(ink.clearTool, hasToolbar && tool !== null)

  // Undo and redo belong to the top-bar owner, a canvas host keeps its own
  useUndoRedoKeys(undo, redo, hasToolbar && active)

  const renderPageOverlay = useCallback((page: number, pageWidth: number) => (
    <PageInk
      strokes={pages.get(page)}
      scale={pageWidth / PAGE_UNITS}
      clip={clipToPages}
      live={live?.page === page ? live : null}
      livePathRef={livePathRef}
    />
  ), [pages, clipToPages, live])

  // Layout effect: the viewer shows the new ink before the browser paints
  useLayoutEffect(() => {
    onPageOverlay(renderPageOverlay)
    return () => onPageOverlay(undefined)
  }, [onPageOverlay, renderPageOverlay])

  const syncFailed = status === "error" || status === "offline"

  return (
    <>
      {syncFailed && !loaded && <AnnotationsNotice topInset={topInset} onRetry={retry} />}
      <InTopBar name="pdf">
        <div data-ink-tool={tool ?? undefined} className="flex items-center gap-1">
          <InkTools ink={ink} />
          {SEPARATOR}
          <UndoRedoButtons onUndo={undo} onRedo={redo} canUndo={canUndo} canRedo={canRedo} />
          {SEPARATOR}
          <DownloadAnnotatedPdfButton path={path} strokes={loaded ? doc.strokes : null} />
          {syncFailed && loaded && <span role="status" className="ml-1 text-[10px] text-danger">Annotations not saved</span>}
        </div>
      </InTopBar>
    </>
  )
})

/** Saves the PDF with its annotations drawn into the pages. Disabled until the annotations load, red after a failed download until the next one works. */
function DownloadAnnotatedPdfButton({ path, strokes }: { path: string; strokes: StrokeData[] | null }) {
  const [failed, setFailed] = useState(false)
  const [busy, setBusy] = useState(false)

  const download = async () => {
    if (!strokes || busy) return
    setBusy(true)
    try {
      const pdf = await fetchBytes(fileViewerRawUrl(path))
      // pdf-lib loads on the first download only, the viewer's bundle stays as it was.
      const { annotatedPdfBytes } = await import("./annotatedPdfExport")
      const bytes = await annotatedPdfBytes(await pdf.arrayBuffer(), strokes)
      saveBlob(new Blob([bytes as BlobPart], { type: "application/pdf" }), annotatedFileName(path))
      setFailed(false)
    } catch {
      setFailed(true)
    } finally {
      setBusy(false)
    }
  }

  return <IconButton icon={Download} label="Download annotated PDF" onClick={() => void download()} disabled={!strokes || busy} danger={failed} />
}

/** One page's ink: highlights blend into the page under the pen strokes. Unclipped strokes spill into the margins. */
const PageInk = memo(function PageInk({ strokes, scale, clip, live, livePathRef }: {
  strokes: StrokeData[] | undefined
  scale: number
  clip: boolean
  live: LiveStroke | null
  livePathRef: RefObject<SVGPathElement | null>
}) {
  if (!strokes && !live) return null
  const { highlights, pen } = splitHighlights(strokes ?? [])
  const layer = cn("pdf-ink absolute inset-0 h-full w-full pointer-events-none", clip ? "overflow-hidden" : "overflow-visible")
  const transform = `scale(${scale})`
  const livePath = (highlight: boolean) => live && live.highlight === highlight && (
    <path ref={livePathRef} fill={live.color} className={inkClass(live.color)} />
  )
  return (
    <>
      <svg className={cn(layer, "ink-highlight")} aria-hidden>
        <g transform={transform}>
          {highlights.map((stroke) => <path key={stroke.id} d={strokePath(stroke)} fill={stroke.color} />)}
          {livePath(true)}
        </g>
      </svg>
      <svg className={layer} aria-hidden>
        <g transform={transform}>
          {pen.map((stroke) => <path key={stroke.id} d={strokePath(stroke)} fill={stroke.color} className={inkClass(stroke.color)} />)}
          {livePath(false)}
        </g>
      </svg>
    </>
  )
})

function inkClass(color: string): string | undefined {
  return color === DEFAULT_PEN_COLOR ? "pdf-ink-default" : undefined
}
