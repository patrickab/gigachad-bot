// The scrolling PDF viewer: stays quick on long documents and swaps in a rebuilt one without a flash.
// A document that does not load shows its error in place of the pages.
"use client"

import { useCallback, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react"
import { flushSync } from "react-dom"
import { Document } from "react-pdf"
import "react-pdf/dist/Page/AnnotationLayer.css"
import "react-pdf/dist/Page/TextLayer.css"
import "./pdf/pdf.css"
import { useDebouncedValue } from "@/hooks/useDebouncedValue"
import { useEventListener } from "@/hooks/useEventListener"
import { PdfLoadFailure } from "./pdf/PdfLoadFailure"
import { PdfPageSlot } from "./pdf/PdfPageSlot"
import { PdfZoomControls } from "./pdf/PdfZoomControls"
import { useDevicePixelRatio } from "./pdf/pdfCanvas"
import { openPage, PAGE_GAP, PAGE_SIDE_GAP, pagesHeight, pageTop, readPageAspect, readPageAspects, RENDER_WIDTH, scrollTopAfterWidthChange, type PdfDocument } from "./pdf/pdfLayout"
import { clickedWord, doubleClickedWord, revealedY, type PdfWord } from "./pdf/pdfText"
import { PDF_OPTIONS } from "./pdf/pdfjsWorker"
import { usePdfPageWindow } from "./pdf/usePdfPageWindow"
import { usePdfZoom } from "./pdf/usePdfZoom"

/** Page `width`, and the space above the first page and below the last, in px. */
export type PdfPageBox = { width: number; top: number; bottom: number }

/** A spot to bring into view: the page's first text line that holds one of `words`, else `y` PDF points down from its top. A new `key` reveals it again. */
export type PdfReveal = { page: number; y: number; words?: readonly string[]; key: number }

/** Shape of a page until its size is known. */
const A4_ASPECT = Math.SQRT2
/** Share of the scroller's height above a revealed spot. */
const REVEAL_SHARE_ABOVE = 1 / 3
/** How long the mark on a revealed spot takes to fade out. */
const REVEAL_MARK_MS = 1500
/** Pages are drawn anew once the viewer's width rests this long, until then their pictures scale: a drag would else redraw them every frame. */
const WIDTH_SETTLE_MS = 150

/** `aspects`: height / width per page. */
type PdfLayout = { url: string; pdf: PdfDocument; aspects: number[] }

function ignore() {}

/** Loads only the byte ranges the shown pages need: on a slow link the rest of the file would compete with them. */
const RANGE_LOADING = { ...PDF_OPTIONS, disableStream: true, disableAutoFetch: true }

/** Shows a PDF's pages in a scroller with zoom controls. A new `url` starts over, unless `documentKey` stays the same. */
export function PdfViewer({
  url,
  onPageAspect,
  initialPage = 1,
  onPageChange,
  topInset = 0,
  renderPageOverlay,
  onScrollerChange,
  documentKey,
  onPageRenderSettled,
  onLoadFailed,
  pageBox,
  onPageDoubleClick,
  reveal,
}: {
  /** Must name bytes that never change: the file loads in ranges, and those of two builds mix into an invalid PDF. */
  url: string
  /** Gets the first page's height / width. */
  onPageAspect?: (ratio: number) => void
  initialPage?: number
  onPageChange?: (page: number) => void
  /** Px of the viewer under a floating bar: pages start below it and scroll on underneath. */
  topInset?: number
  /** Draws over each page, unclipped. `pageWidth` is the rendered width in px. */
  renderPageOverlay?: (page: number, pageWidth: number, pageCount: number) => ReactNode
  onScrollerChange?: (scroller: HTMLDivElement | null) => void
  /** A new `url` under the same key replaces the shown pages once its own have drawn, and keeps zoom and scroll position. */
  documentKey?: string
  /** Gets the shown url each time one of its pages finished drawing, or failed to, and when a new url swaps in. */
  onPageRenderSettled?: (url: string) => void
  /** Gets a url whose document did not load. */
  onLoadFailed?: (url: string) => void
  pageBox?: PdfPageBox
  /** Gets the spot in PDF points from the page's top-left corner, and the word selected there or else nearest to it. */
  onPageDoubleClick?: (page: number, x: number, y: number, word: PdfWord) => void
  /** Scrolls to its spot once the document has laid out, and marks it briefly. */
  reveal?: PdfReveal
}) {
  const identity = documentKey ?? url
  const [shownUrl, setShownUrl] = useState(url)
  const [shownIdentity, setShownIdentity] = useState(identity)
  const [layout, setLayout] = useState<PdfLayout | null>(null)
  const [incoming, setIncoming] = useState<PdfLayout | null>(null)
  const [incomingSettled, setIncomingSettled] = useState<ReadonlySet<number>>(() => new Set())
  const [loadError, setLoadError] = useState<Error | null>(null)
  const [swapped, setSwapped] = useState<PdfLayout | null>(null)
  // The document each layer loaded last, so a superseded load never lays out
  const shownLoadRef = useRef<PdfDocument | null>(null)
  const incomingLoadRef = useRef<PdfDocument | null>(null)
  if (url !== shownUrl && !(documentKey !== undefined && identity === shownIdentity && layout?.url === shownUrl)) setShownUrl(url)
  if (identity !== shownIdentity) setShownIdentity(identity)
  const incomingUrl = url === shownUrl ? null : url
  const [incomingFor, setIncomingFor] = useState<string | null>(null)
  if (incomingFor !== incomingUrl) {
    setIncomingFor(incomingUrl)
    setIncoming(null)
    setIncomingSettled(new Set())
  }
  useLayoutEffect(() => {
    incomingLoadRef.current = null
  }, [incomingUrl])
  const numPages = layout?.aspects.length ?? null
  const pageAspects = layout?.aspects ?? null
  const rootRef = useRef<HTMLDivElement>(null)
  const scrollRef = useRef<HTMLDivElement>(null)
  const pagesRef = useRef<HTMLDivElement>(null)
  const [availWidth, setAvailWidth] = useState<number | null>(null)
  // Both scrollbar gutters together, 0 for overlay scrollbars
  const [scrollbarGutters, setScrollbarGutters] = useState(0)
  const [lightPaper, setLightPaper] = useState(false)
  const restoredPageUrlRef = useRef<string | null>(null)
  const pageRef = useRef(1)
  const onPageChangeRef = useRef(onPageChange)
  const onScrollerChangeRef = useRef(onScrollerChange)
  const onPageRenderSettledRef = useRef(onPageRenderSettled)
  const onPageAspectRef = useRef(onPageAspect)
  const onPageDoubleClickRef = useRef(onPageDoubleClick)
  useLayoutEffect(() => {
    onPageChangeRef.current = onPageChange
    onScrollerChangeRef.current = onScrollerChange
    onPageRenderSettledRef.current = onPageRenderSettled
    onPageAspectRef.current = onPageAspect
    onPageDoubleClickRef.current = onPageDoubleClick
  })
  const notifyPageRenderSettled = useCallback(() => onPageRenderSettledRef.current?.(shownUrl), [shownUrl])
  const onIncomingPageRenderSettled = useCallback((pageNumber: number) => {
    setIncomingSettled((settled) => (settled.has(pageNumber) ? settled : new Set(settled).add(pageNumber)))
  }, [])
  const setScroller = useCallback((scroller: HTMLDivElement | null) => {
    scrollRef.current = scroller
    onScrollerChangeRef.current?.(scroller)
  }, [])
  const devicePixelRatio = useDevicePixelRatio()
  const ready = numPages != null && availWidth != null && pageAspects != null
  const { nearPages, keepPages, slotsRef, registerSlot, onPlaceholderChange, activePlaceholderTarget, markScrolled } = usePdfPageWindow(scrollRef, ready, pageRef)

  if (incoming !== null && incoming.url === incomingUrl && [...nearPages].every((page) => page > incoming.aspects.length || incomingSettled.has(page))) {
    setShownUrl(incoming.url)
    setLayout(incoming)
    setIncoming(null)
    setSwapped(incoming)
  }
  useEffect(() => {
    if (!swapped) return
    onPageAspectRef.current?.(swapped.aspects[0])
    onPageRenderSettledRef.current?.(swapped.url)
  }, [swapped])

  const hasPageBox = pageBox !== undefined
  useEffect(() => {
    const el = rootRef.current
    if (!el) return

    let timer: ReturnType<typeof setTimeout> | null = null
    const update = () => {
      if (el.clientWidth > 0) setAvailWidth(el.clientWidth)
      const scroller = scrollRef.current
      if (scroller) setScrollbarGutters(scroller.offsetWidth - scroller.clientWidth)
    }

    update()

    const ro = new ResizeObserver(() => {
      // In the same frame as the page box, else the pages keep their old width for a moment
      if (hasPageBox) { flushSync(update); return }
      if (timer) clearTimeout(timer)
      timer = setTimeout(update, 150)
    })
    ro.observe(el)
    return () => { ro.disconnect(); if (timer) clearTimeout(timer) }
  }, [hasPageBox])

  const renderWidth = availWidth == null ? RENDER_WIDTH : Math.round(Math.min(pageBox?.width ?? RENDER_WIDTH, availWidth - scrollbarGutters - 2 * PAGE_SIDE_GAP))
  const zoomState = usePdfZoom({ scrollRef, pagesRef, pageAspects, renderWidth })
  const { settledZoom, stretch } = zoomState
  const pageWidth = Math.round(renderWidth * settledZoom)
  // A zoom has rested already when it lays the pages out
  const rasterPageWidth = Math.round(useDebouncedValue(renderWidth, WIDTH_SETTLE_MS) * settledZoom)

  useEventListener(scrollRef, "keydown", (e) => {
    if (!numPages) return
    const el = e.currentTarget as HTMLElement
    const dir = (e.key === "ArrowUp" || e.key === "ArrowLeft") ? -1
      : (e.key === "ArrowDown" || e.key === "ArrowRight") ? 1 : 0
    if (dir === 0) return
    e.preventDefault()
    const pageH = el.scrollHeight / numPages
    const current = pageH > 0 ? Math.round(el.scrollTop / pageH) : 0 // 0-based
    const target = Math.min(numPages - 1, Math.max(0, current + dir))
    if (target === current) return
    const node = el.querySelector(`[data-page-number="${target + 1}"]`) as HTMLElement | null
    node?.scrollIntoView({ behavior: "smooth", block: "start" })
  })

  const loadDocument = useCallback(async (layerUrl: string, incomingLayer: boolean, pdf: PdfDocument) => {
    const loadRef = incomingLayer ? incomingLoadRef : shownLoadRef
    loadRef.current = pdf
    const firstAspect = await readPageAspect(pdf, 1)
    if (loadRef.current !== pdf) return
    // The first page's shape stands in for all pages until every page is read
    const assumedAspect = firstAspect ?? A4_ASPECT
    const loaded = { url: layerUrl, pdf, aspects: Array.from({ length: pdf.numPages }, () => assumedAspect) }
    if (incomingLayer) setIncoming(loaded)
    else setLayout(loaded)
    if (!incomingLayer && firstAspect !== null) onPageAspectRef.current?.(firstAspect)
    const aspects = await readPageAspects(pdf, assumedAspect)
    // The layer may have swapped in meanwhile
    const withAspects = (current: PdfLayout | null) => (current?.pdf === pdf ? { ...current, aspects } : current)
    setLayout(withAspects)
    setIncoming(withAspects)
  }, [])

  const showFailedLoad = useCallback((failedUrl: string) => {
    setShownUrl(failedUrl)
    setLayout(null)
    setIncoming(null)
  }, [])

  useLayoutEffect(() => {
    restoredPageUrlRef.current = null
    pageRef.current = 1
  }, [identity])

  // Keep the spot at the viewport's top edge in place when the width changes. A zoom positions itself (usePdfZoom)
  const prevRenderWidthRef = useRef(renderWidth)
  useLayoutEffect(() => {
    const prev = prevRenderWidthRef.current
    prevRenderWidthRef.current = renderWidth
    const el = scrollRef.current
    if (!el || prev === renderWidth || prev <= 0) return
    if (pageAspects?.length) el.scrollTop = scrollTopAfterWidthChange(el.scrollTop, pageAspects, Math.round(prev * settledZoom), pageWidth)
    else el.scrollTop *= renderWidth / prev
    el.scrollLeft *= renderWidth / prev
  }, [renderWidth, pageWidth, settledZoom, pageAspects])

  useLayoutEffect(() => {
    const el = scrollRef.current
    const page = Math.min(numPages ?? 1, Math.max(1, initialPage))
    const firstPageEl = slotsRef.current.get(1)
    const pageEl = slotsRef.current.get(page)
    if (!el || !ready || !firstPageEl || !pageEl || restoredPageUrlRef.current === identity) return
    // offsetTop, as client rects carry the CSS scale of a drawing canvas around the viewer
    el.scrollTop = pageEl.offsetTop - firstPageEl.offsetTop
    pageRef.current = page
    restoredPageUrlRef.current = identity
  }, [ready, identity, initialPage, numPages, renderWidth, settledZoom, pageAspects, slotsRef])

  const goToPage = useCallback(({ pageNumber }: { pageNumber: number }) => {
    const el = scrollRef.current
    const firstPageEl = slotsRef.current.get(1)
    const pageEl = slotsRef.current.get(pageNumber)
    if (!el || !firstPageEl || !pageEl) return
    el.scrollTo({ top: pageEl.offsetTop - firstPageEl.offsetTop, behavior: "smooth" })
  }, [slotsRef])

  const trackVisiblePage = useCallback(() => {
    const el = scrollRef.current
    if (!el || numPages == null) return
    const top = el.getBoundingClientRect().top + topInset + 1
    let page = 1
    for (const [number, pageEl] of slotsRef.current) {
      if (pageEl.getBoundingClientRect().top > top) break
      page = number
    }
    if (page === pageRef.current) return
    pageRef.current = page
    onPageChangeRef.current?.(page)
  }, [numPages, topInset, slotsRef])

  const shownPdf = layout?.pdf
  const reportPageDoubleClick = useCallback(async (event: React.MouseEvent) => {
    const slot = (event.target as Element).closest<HTMLElement>(".pdf-page[data-page-number]")
    if (!onPageDoubleClickRef.current || !slot || !shownPdf) return
    const page = Number(slot.dataset.pageNumber)
    const box = slot.getBoundingClientRect()
    if (box.width <= 0 || box.height <= 0) return
    const across = (event.clientX - box.left) / box.width
    const down = (event.clientY - box.top) / box.height
    // The browser has selected the word before it sends the dblclick event
    const selected = doubleClickedWord(slot, event.clientX)
    const pdfPage = await openPage(shownPdf, page)
    if (pdfPage === null) return
    const { width, height } = pdfPage.getViewport({ scale: 1 })
    const [x, y] = [across * width, down * height]
    onPageDoubleClickRef.current?.(page, x, y, await clickedWord(pdfPage, x, y, selected))
  }, [shownPdf])

  // `down` is the mark's share of the page's height
  const [revealMark, setRevealMark] = useState<{ key: number; page: number; down: number } | null>(null)
  const revealedKeyRef = useRef<number | null>(null)
  useEffect(() => {
    const el = scrollRef.current
    if (!reveal || !ready || !shownPdf || !pageAspects || !el || revealedKeyRef.current === reveal.key) return
    const page = Math.min(pageAspects.length, Math.max(1, Math.round(reveal.page)))
    let cancelled = false
    const revealSpot = async () => {
      const pdfPage = await openPage(shownPdf, page)
      if (pdfPage === null) return
      const y = await revealedY(pdfPage, reveal.y, reveal.words)
      if (cancelled) return
      const { height } = pdfPage.getViewport({ scale: 1 })
      const down = height > 0 ? Math.min(1, Math.max(0, y / height)) : 0
      const spot = (pageBox?.top ?? topInset) + pageTop(pageAspects, pageWidth, page) + down * Math.round(pageWidth * pageAspects[page - 1])
      el.scrollTop = Math.max(0, spot - el.clientHeight * REVEAL_SHARE_ABOVE)
      revealedKeyRef.current = reveal.key
      setRevealMark({ key: reveal.key, page, down })
    }
    void revealSpot()
    return () => { cancelled = true }
  }, [reveal, ready, shownPdf, pageAspects, pageWidth, pageBox?.top, topInset])
  useEffect(() => {
    if (!revealMark) return
    const timer = setTimeout(() => setRevealMark(null), REVEAL_MARK_MS)
    return () => clearTimeout(timer)
  }, [revealMark])
  const pageOverlay = useCallback((page: number, width: number) => (
    <>
      {renderPageOverlay?.(page, width, numPages ?? 0)}
      {revealMark?.page === page && (
        <span
          key={revealMark.key}
          aria-hidden
          className="pdf-reveal-mark pointer-events-none absolute inset-x-0 h-6 -translate-y-1/2 bg-ink-subtle/25 opacity-0 transition-opacity duration-[1500ms] ease-out starting:opacity-100"
          style={{ top: `${revealMark.down * 100}%` }}
        />
      )}
    </>
  ), [renderPageOverlay, revealMark, numPages])

  return (
    <div
      ref={rootRef}
      className={`relative flex flex-col${lightPaper ? " pdf-light-paper" : ""}`}
      style={{ width: "100%", height: "100%", minHeight: 0 }}
    >
      <PdfZoomControls
        hostRef={rootRef}
        zoom={zoomState}
        topInset={topInset}
        pageRightGap={availWidth == null ? 0 : (availWidth - pageWidth * stretch) / 2}
        lightPaper={lightPaper}
        setLightPaper={setLightPaper}
      />
      <div
        ref={setScroller}
        // A page box sets the page width exactly, a scrollbar gutter would narrow the pages
        className={`pdf-scroll flex-1 min-h-0 overflow-auto focus:outline-none ${pageBox ? "[scrollbar-width:none]" : "[scrollbar-gutter:stable_both-edges]"}`}
        tabIndex={0}
        onScroll={() => {
          markScrolled()
          trackVisiblePage()
        }}
        onDoubleClick={(event) => void reportPageDoubleClick(event)}
        // Native scroll anchoring would correct the position a second time after a width change
        style={{
          overflowAnchor: "none",
          paddingTop: pageBox?.top ?? topInset,
          paddingBottom: pageBox && Math.max(0, pageBox.bottom - PAGE_GAP),
        }}
      >
        {/* Each url gets its own Document: pages kept across a url change would render against the destroyed old one */}
        {(incomingUrl === null ? [shownUrl] : [shownUrl, incomingUrl]).map((layerUrl) => {
          const incomingLayer = layerUrl === incomingUrl
          const loaded = incomingLayer ? incoming : ready ? layout : null
          const aspects = availWidth != null && loaded?.url === layerUrl ? loaded.aspects : null
          return (
            <div key={layerUrl} inert={incomingLayer} className={incomingLayer ? "invisible h-0 overflow-hidden" : undefined}>
              <Document
                file={layerUrl}
                suspense={false}
                onLoadSuccess={(pdf) => loadDocument(layerUrl, incomingLayer, pdf)}
                onLoadError={(error) => {
                  setLoadError(error)
                  onLoadFailed?.(layerUrl)
                  if (incomingLayer) showFailedLoad(layerUrl)
                }}
                error={<PdfLoadFailure url={layerUrl} error={loadError} />}
                onItemClick={goToPage}
                externalLinkTarget="_blank"
                externalLinkRel="noopener noreferrer"
                options={RANGE_LOADING}
                loading={documentKey === undefined ? undefined : null}
              >
                {loaded && aspects && (
                  <div ref={incomingLayer ? undefined : pagesRef} style={{ width: pageWidth * stretch, height: pagesHeight(aspects, pageWidth) * stretch }} className="mx-auto">
                    <div style={{ width: pageWidth, transformOrigin: "0 0", transform: stretch === 1 ? undefined : `scale(${stretch})` }}>
                      {aspects.map((aspect, index) => (
                        <PdfPageSlot
                          key={`${identity}:${index}`}
                          pageNumber={index + 1}
                          width={pageWidth}
                          height={Math.round(pageWidth * aspect)}
                          rasterWidth={rasterPageWidth}
                          devicePixelRatio={devicePixelRatio}
                          mounted={nearPages.has(index + 1)}
                          keep={!incomingLayer && keepPages.has(index + 1)}
                          rendersPlaceholder={!incomingLayer && activePlaceholderTarget === index + 1}
                          pdf={loaded.pdf}
                          onPlaceholderChange={incomingLayer ? ignore : onPlaceholderChange}
                          registerSlot={incomingLayer ? ignore : registerSlot}
                          renderPageOverlay={pageOverlay}
                          onRenderSettled={incomingLayer ? onIncomingPageRenderSettled : notifyPageRenderSettled}
                        />
                      ))}
                    </div>
                  </div>
                )}
              </Document>
            </div>
          )
        })}
      </div>
    </div>
  )
}
