// One window of a talk: loads the deck's PDF, turns keys into slide changes (`useSlidePosition`) and shows
// `SlideView` (audience) or `PresenterView`. The audience's black is fixed, a projected slide follows no theme.
"use client"

import { useMemo, useState } from "react"
import { Document } from "react-pdf"
import { PDF_OPTIONS } from "@/components/content/pdf/pdfjsWorker"
import { readPageAspects, type PdfDocument } from "@/components/content/pdf/pdfLayout"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { useEventListener } from "@/hooks/useEventListener"
import { cn } from "@/lib/utils"
import type { PresentParams } from "./presentParams"
import { PresenterView } from "./PresenterView"
import { deckKey, videoSrcOf } from "./slideEmbeds"
import { FALLBACK_ASPECT, SlideView } from "./SlideView"
import { useAudienceWindow } from "./useAudienceWindow"
import { useSlidePosition } from "./useSlidePosition"

/** Fullscreen needs a user gesture, so this only runs from a key or click handler. */
function enterFullscreen() {
  if (!document.fullscreenElement) document.documentElement.requestFullscreen?.().catch(() => {})
}

function exitFullscreen() {
  if (document.fullscreenElement) document.exitFullscreen().catch(() => {})
}

type Deck = { pdf: PdfDocument; aspects: number[] }

/** One presentation window: `audience` shows the slide alone on black, `presenter` adds the next slide, notes and a timer. The slide follows every window on `channel`. */
export function PresentationWindow({ pdfUrl, role, channel }: PresentParams) {
  const [deck, setDeck] = useState<Deck | null>(null)
  const [timerResets, setTimerResets] = useState(0)
  const pageCount = deck?.pdf.numPages ?? 0
  const { page, go } = useSlidePosition(channel, pageCount)
  const audience = useAudienceWindow({ pdfUrl, role: "audience", channel })
  const videoSrc = useMemo(() => videoSrcOf(pdfUrl), [pdfUrl])

  const next = () => go(page + 1)
  const previous = () => go(page - 1)
  const toggleFullscreen = () => (document.fullscreenElement ? exitFullscreen() : enterFullscreen())
  const resetTimer = () => setTimerResets((count) => count + 1)
  const openAudience = () => audience.open()
  // Enter only enters fullscreen, it never changes the slide. A opens the audience window, the presenter's only
  const keyHandlers: Record<string, () => void> = {
    ArrowRight: next,
    ArrowDown: next,
    " ": next,
    PageDown: next,
    ArrowLeft: previous,
    ArrowUp: previous,
    PageUp: previous,
    Home: () => go(1),
    End: () => go(pageCount),
    Enter: enterFullscreen,
    f: toggleFullscreen,
    F: toggleFullscreen,
    Escape: exitFullscreen,
    r: resetTimer,
    R: resetTimer,
    ...(role === "presenter" && { a: openAudience, A: openAudience }),
  }

  useEventListener("window", "keydown", (event) => {
    if (event.altKey || event.ctrlKey || event.metaKey) return
    const handler = keyHandlers[event.key]
    if (!handler) return
    event.preventDefault()
    handler()
  })

  // An embedded applet holds the keyboard and hands back the keys it does not use
  useEventListener("window", "message", (event) => {
    const key = deckKey(event.data)
    if (key !== null) keyHandlers[key]?.()
  })

  const load = async (pdf: PdfDocument) => setDeck({ pdf, aspects: await readPageAspects(pdf, FALLBACK_ASPECT) })

  return <Document
    file={pdfUrl}
    suspense={false}
    options={PDF_OPTIONS}
    onLoadSuccess={load}
    loading={<LoadingPlaceholder size="fill" />}
    error={<div className="flex h-full items-center justify-center text-sm text-ink-faint">Could not load the PDF</div>}
    className={cn("h-dvh", role === "audience" ? "bg-[#000]" : "bg-paper text-ink")}
  >
    {deck && (role === "audience"
      ? <main aria-label="Slide" className="h-full" onClick={enterFullscreen}>
        <SlideView pageNumber={page} aspects={deck.aspects} pdf={deck.pdf} videoSrc={videoSrc} />
      </main>
      : <PresenterView pdf={deck.pdf} aspects={deck.aspects} page={page} timerResets={timerResets} audience={audience} videoSrc={videoSrc} />)}
  </Document>
}
