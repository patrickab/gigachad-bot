// The LaTeX workbench's pane for the built PDF: swaps in new builds, shows build progress and takes clicks on pages and gaps.
"use client"

import { useCallback, useLayoutEffect, useRef, useState } from "react"
import { LazyPdfViewer } from "@/components/content/LazyPdfViewer"
import type { PdfPageBox, PdfReveal } from "@/components/content/PdfViewer"
import { PAGE_GAP } from "@/components/content/pdf/pdfLayout"
import type { PdfWord } from "@/components/content/pdf/pdfText"

/** The gap sits in the page's bottom margin, so it shifts no layout. */
function SlideGapButton({ page, marked, onClick }: { page: number; marked: boolean; onClick: (page: number) => void }) {
  return (
    <button
      type="button"
      tabIndex={-1}
      aria-label={`Gap after page ${page}`}
      aria-pressed={marked}
      className="group absolute inset-x-0 top-full z-10 flex cursor-pointer items-center focus:outline-none"
      style={{ height: PAGE_GAP }}
      onClick={() => onClick(page)}
      // A double-click here is not one on the page above
      onDoubleClick={(event) => event.stopPropagation()}
    >
      <span className={`h-0.5 w-full rounded-full transition-opacity ${marked ? "bg-ink opacity-100" : "bg-ink-subtle opacity-0 group-hover:opacity-100"}`} />
    </button>
  )
}

/**
 * The built PDF. A new `url` for the same `documentKey` reloads in place, keeping zoom and scroll position.
 * The old build stays on screen until the new one has drawn. A new one that cannot be loaded replaces it with the load error.
 */
export function LatexPdfPane({ url, documentKey, building, emptyMessage, pageBox, onPageDoubleClick, reveal, slideGap, onPageRenderSettled }: {
  url: string | null
  documentKey: string | null
  building: boolean
  /** Shown while there is no PDF and no build runs. */
  emptyMessage: string | null
  pageBox: PdfPageBox
  /** `x` and `y` are PDF points from the page's top-left corner, `word` is the clicked or nearest one. */
  onPageDoubleClick?: (page: number, x: number, y: number, word: PdfWord) => void
  /** A spot to scroll to and mark, a new `key` repeats it. */
  reveal?: PdfReveal
  /** Makes the gaps between pages clickable: `onChoose` gets the page above, Escape calls `onClear`. */
  slideGap?: { marked: number | null; onChoose: (page: number) => void; onClear: () => void }
  /** A page of the PDF has drawn, or failed to. */
  onPageRenderSettled?: () => void
}) {
  // The url whose pages are on screen, null before the first PDF drew
  const [shownUrl, setShownUrl] = useState<string | null>(null)
  const [failedUrl, setFailedUrl] = useState<string | null>(null)
  const isSwappingIn = shownUrl !== null && url !== null && url !== shownUrl && url !== failedUrl

  // The parent hands in a new `onChoose` on every render
  const chooseRef = useRef(slideGap?.onChoose)
  useLayoutEffect(() => {
    chooseRef.current = slideGap?.onChoose
  })
  const choose = useCallback((page: number) => chooseRef.current?.(page), [])
  const hasSlideGaps = slideGap !== undefined
  const marked = slideGap?.marked ?? null
  // Stable while the mark stays, so pages do not redraw their overlays on every parent render
  const renderGap = useCallback((page: number, _pageWidth: number, pageCount: number) => (
    page < pageCount && <SlideGapButton page={page} marked={marked === page} onClick={choose} />
  ), [marked, choose])

  return (
    <div
      className="relative h-full overflow-hidden"
      onKeyDown={(event) => {
        if (event.key !== "Escape" || slideGap?.marked == null) return
        // Else the same press closes the document
        event.preventDefault()
        slideGap.onClear()
      }}
    >
      {(building || isSwappingIn) && (
        <div role="progressbar" aria-label="Building" className="absolute inset-x-0 top-0 z-10 h-0.5 overflow-hidden">
          <div className="indeterminate-bar h-full rounded-full bg-ink-faint" />
        </div>
      )}
      {url && documentKey ? (
        <div className="h-full">
          <LazyPdfViewer
            url={url}
            documentKey={documentKey}
            pageBox={pageBox}
            onPageRenderSettled={(settledUrl) => {
              setShownUrl(settledUrl)
              onPageRenderSettled?.()
            }}
            onLoadFailed={setFailedUrl}
            onPageDoubleClick={onPageDoubleClick}
            reveal={reveal}
            renderPageOverlay={hasSlideGaps ? renderGap : undefined}
          />
        </div>
      ) : (
        <div className="flex h-full items-center justify-center text-xs text-ink-subtle">{building ? "Building…" : emptyMessage}</div>
      )}
    </div>
  )
}
