// Draws one slide of a deck for `PresentationWindow` and `PresenterView`, with the live applets and videos
// that `slideEmbeds` finds in the PDF's links. The play badge's colours are fixed, a slide follows no theme.
"use client"

import { useEffect, useMemo, useRef, useState } from "react"
import { Play } from "lucide-react"
import { Page } from "react-pdf"
import type { PdfDocument } from "@/components/content/pdf/pdfLayout"
import { useElementSize } from "@/hooks/useElementSize"
import { cn } from "@/lib/utils"
import { deckFrames, frameStep, isVideoUrl, useDeckEmbeds, type SlideBox, type VideoSource } from "./slideEmbeds"
import "@/components/content/pdf/pdf.css"

/** 4:3, the aspect of a slide whose size is unknown or failed to load. */
export const FALLBACK_ASPECT = 3 / 4

/** A box on the slide as the CSS position of an absolutely placed overlay. */
function overlayStyle({ left, top, width, height }: SlideBox) {
  return { left: `${100 * left}%`, top: `${100 * top}%`, width: `${100 * width}%`, height: `${100 * height}%` }
}

/** Page `pageNumber` scaled to fit the box and centered in it, in the PDF's true colours (no dark-theme inversion). The last drawn page stays up until the next one has rendered, so changing slides never flashes. With `pdf`, every link of the deck whose address carries `embed=1` is loaded up front in a live frame, which covers the link and takes the keyboard while its slide shows. Consecutive pages that link the same address (a slide's overlays) share one frame, which learns from `deck-shown` which of them shows as its `step`. With `videoSrc`, every link of the deck that names a video file plays over its still as its slide shows, without player controls: a click pauses or resumes it, a play badge marks it while it does not play, and the clip ending or the slide being left shows the still again. `videosMuted` plays them without sound, so only one window of a talk speaks. */
export function SlideView({ pageNumber, aspects, pdf, videoSrc, videosMuted = false }: { pageNumber: number; aspects: number[]; pdf?: PdfDocument; videoSrc?: VideoSource; videosMuted?: boolean }) {
  const boxRef = useRef<HTMLDivElement>(null)
  const { width, height } = useElementSize(boxRef)
  const [drawn, setDrawn] = useState<number | null>(null)
  const embeds = useDeckEmbeds(pdf)
  const frames = useMemo(() => deckFrames(embeds), [embeds])
  const framesRef = useRef(new Map<string, HTMLIFrameElement>())
  const shownFrame = () => {
    const shown = frames.find((frame) => frameStep(frame, pageNumber) >= 0)
    return shown ? framesRef.current.get(shown.key) : undefined
  }
  const pageAspect = aspects[pageNumber - 1] ?? FALLBACK_ASPECT
  const shownWidth = Math.floor(Math.min(width, height / pageAspect))

  const tellFramesWhetherShown = () => {
    for (const frame of frames) {
      const step = frameStep(frame, pageNumber)
      framesRef.current.get(frame.key)?.contentWindow?.postMessage({ type: "deck-shown", shown: step >= 0, step: Math.max(step, 0) }, "*")
    }
  }

  // A hidden applet pauses. The keyboard goes to the shown applet, and back to the deck on a slide without one
  useEffect(() => {
    tellFramesWhetherShown()
    const frame = shownFrame()
    if (frame) frame.focus()
    else if (document.activeElement instanceof HTMLIFrameElement) document.activeElement.blur()
  })
  const layers = drawn === null || drawn === pageNumber ? [pageNumber] : [drawn, pageNumber]

  return <div ref={boxRef} className="pdf-true-colors relative h-full w-full overflow-hidden">
    {layers.map((layer) => {
      const pageWidth = Math.floor(Math.min(width, height / (aspects[layer - 1] ?? FALLBACK_ASPECT)))
      const waiting = layer !== drawn && drawn !== null
      return <div key={layer} aria-hidden={waiting || undefined} className={cn("absolute inset-0 flex items-center justify-center", waiting && "invisible")}>
        {pageWidth > 0 && <Page
          pageNumber={layer}
          width={pageWidth}
          renderTextLayer={false}
          renderAnnotationLayer={false}
          loading={null}
          onRenderSuccess={() => setDrawn(layer)}
        />}
      </div>
    })}
    {frames.length > 0 && shownWidth > 0 && <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
      <div className="relative" style={{ width: shownWidth, height: shownWidth * pageAspect }}>
        {frames.map((frame) => {
          const step = frameStep(frame, pageNumber)
          const isShown = step >= 0
          const box = frame.pages[Math.max(step, 0)]
          if (isVideoUrl(frame.url)) {
            const src = isShown ? videoSrc?.(frame.url) : null
            // Unmounting on leaving the slide stops the clip and rewinds it. A slide's overlays share the frame, so they keep one player
            return src ? <SlideVideo key={frame.key} src={src} box={box} muted={videosMuted} /> : null
          }
          return <iframe
            key={frame.key}
            ref={(element) => {
              if (element) framesRef.current.set(frame.key, element)
              else framesRef.current.delete(frame.key)
            }}
            src={frame.url}
            title="Slide applet"
            tabIndex={isShown ? 0 : -1}
            onLoad={() => {
              tellFramesWhetherShown()
              shownFrame()?.focus()
            }}
            className={cn("absolute border-0", isShown ? "pointer-events-auto" : "invisible")}
            style={overlayStyle(box)}
          />
        })}
      </div>
    </div>}
  </div>
}

/** Where a slide video is: its still before the first play and after the end, its frames while it plays or pauses. */
type ClipState = "still" | "playing" | "paused"

/** A slide's video over its still, without player controls: it plays as it mounts, a click pauses or resumes it, a play badge marks it while it does not play. */
function SlideVideo({ src, box, muted }: { src: string; box: SlideBox; muted: boolean }) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const [clipState, setClipState] = useState<ClipState>("still")

  useEffect(() => {
    if (videoRef.current) videoRef.current.muted = muted
  }, [muted])
  useEffect(() => {
    const video = videoRef.current
    if (!video) return
    // Browsers refuse sound in a window nobody has clicked yet, as the audience window when slides change by channel: the clip then plays muted
    video.play().catch(() => {
      video.muted = true
      return video.play()
    }).catch(() => {})
  }, [])

  const togglePlaying = () => {
    const video = videoRef.current
    if (!video) return
    if (video.paused) void video.play()
    else video.pause()
  }
  const showStill = () => {
    if (videoRef.current) videoRef.current.currentTime = 0
    setClipState("still")
  }

  return <button
    type="button"
    aria-label={clipState === "playing" ? "Pause slide video" : "Play slide video"}
    onClick={togglePlaying}
    className="pointer-events-auto absolute flex cursor-pointer items-center justify-center focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"
    style={overlayStyle(box)}
  >
    <video
      ref={videoRef}
      src={src}
      preload="auto"
      playsInline
      title="Slide video"
      onPlay={() => setClipState("playing")}
      // A clip's end fires pause before ended: ended then takes it back to the still
      onPause={() => setClipState("paused")}
      onEnded={showStill}
      className={cn("absolute inset-0 h-full w-full object-contain", clipState === "still" && "invisible")}
    />
    {clipState !== "playing" && <span aria-hidden className="relative rounded-full bg-[#000]/60 p-3 text-[#fff]">
      <Play className="size-6 fill-current" />
    </span>}
  </button>
}
