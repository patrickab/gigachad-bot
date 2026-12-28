// Draws one slide of a deck, with the live applets and videos the PDF links to.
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

function overlayStyle({ left, top, width, height }: SlideBox) {
  return { left: `${100 * left}%`, top: `${100 * top}%`, width: `${100 * width}%`, height: `${100 * height}%` }
}

/**
 * A page fitted into its box, in the PDF's true colours. The last drawn page stays up until the next has rendered.
 *
 * - With `pdf`, links carrying `embed=1` show as live frames, which get the keyboard and a `deck-shown` message
 * - With `videoSrc`, linked video files play over their stills, a click pauses or resumes them
 */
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

/** `still` shows the slide's picture under the video: before the first play and after the end. */
type ClipState = "still" | "playing" | "paused"

/** Plays as it mounts. */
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
    className="pointer-events-auto absolute flex cursor-pointer items-center justify-center"
    style={overlayStyle(box)}
  >
    <video
      ref={videoRef}
      src={src}
      preload="auto"
      playsInline
      aria-label="Slide video"
      onPlay={() => setClipState("playing")}
      // A clip's end fires pause before ended: ended then takes it back to the still
      onPause={() => setClipState("paused")}
      onEnded={showStill}
      className={cn("absolute inset-0 h-full w-full object-contain", clipState === "still" && "invisible")}
    />
    {/* Fixed colours: a slide follows no theme */}
    {clipState !== "playing" && <span aria-hidden className="relative rounded-full bg-[#000]/60 p-3 text-[#fff]">
      <Play className="size-6 fill-current" />
    </span>}
  </button>
}
