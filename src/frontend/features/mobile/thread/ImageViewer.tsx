// The phone's full-screen view of one session image: swiping walks the others, Back closes it.
// Its state lies above the transcript, so that the view stays open when the transcript is replaced.
"use client"

import { createContext, memo, useCallback, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react"
import { FileImage } from "@/components/content/MissingFile"
import type { ThreadImage, ThreadItem } from "@/lib/client"
import { FullScreen } from "./ShownView"

/** Marks the history entry that opening adds, which a reload keeps without the view. */
const ENTRY_MARK = "isImageViewer"

/** Every image the transcript draws as a tile, in its order: those sent and those tools returned. */
export function transcriptImages(items: readonly ThreadItem[]): readonly ThreadImage[] {
  return items.flatMap((item) => {
    if (item.kind === "user") return item.images
    return item.kind === "toolCall" ? item.result?.images ?? [] : []
  })
}

/** Opens one of the images in full screen. */
export const ImageViewerContext = createContext<((images: readonly ThreadImage[], openedUrl: string) => void) | null>(null)

interface Opened {
  images: readonly ThreadImage[]
  place: number
}

const ImageViewer = memo(function ImageViewer({ images, place: openedPlace, onClosed }: Opened & { onClosed: () => void }) {
  const [place, setPlace] = useState(openedPlace)
  const stripRef = useRef<HTMLDivElement>(null)
  const isClosingRef = useRef(false)

  useLayoutEffect(() => {
    const strip = stripRef.current
    if (strip) strip.scrollLeft = openedPlace * strip.clientWidth
  }, [openedPlace])

  // Opening added a history entry: Back, also Android's, drops it and closes the view
  useEffect(() => {
    window.addEventListener("popstate", onClosed)
    return () => window.removeEventListener("popstate", onClosed)
  }, [onClosed])

  // Back answers late: a second tap before it must not leave the screen too
  const close = useCallback(() => {
    if (isClosingRef.current) return
    isClosingRef.current = true
    window.history.back()
  }, [])

  return (
    <FullScreen title={images.length > 1 ? `Image ${place + 1} / ${images.length}` : "Image"} onClose={close}>
      <div
        ref={stripRef}
        onScroll={({ currentTarget }) => setPlace(Math.round(currentTarget.scrollLeft / currentTarget.clientWidth))}
        className="flex min-h-0 flex-1 snap-x snap-mandatory overflow-x-auto overscroll-contain [scrollbar-width:none]"
      >
        {images.map((image, index) => (
          <div key={index} className="flex w-full shrink-0 snap-center snap-always items-center justify-center">
            <FileImage src={image.url} name="image" loading="lazy" className="max-h-full max-w-full object-contain" />
          </div>
        ))}
      </div>
    </FullScreen>
  )
})

/** A reload loses the view but keeps its entry, on which the first Back would seem to do nothing: drops it. */
export function useDropLeftoverViewerEntry(): void {
  const isStartCheckedRef = useRef(false)
  useEffect(() => {
    if (isStartCheckedRef.current) return
    isStartCheckedRef.current = true
    if (window.history.state?.[ENTRY_MARK]) window.history.back()
  }, [])
}

export function ImageViewerProvider({ children }: { children: ReactNode }) {
  const [opened, setOpened] = useState<Opened | null>(null)
  const open = useCallback((images: readonly ThreadImage[], openedUrl: string) => {
    window.history.pushState({ [ENTRY_MARK]: true }, "", window.location.href)
    setOpened({ images, place: Math.max(0, images.findIndex((image) => image.url === openedUrl)) })
  }, [])
  const forget = useCallback(() => setOpened(null), [])

  return (
    <ImageViewerContext value={open}>
      {children}
      {opened && <ImageViewer {...opened} onClosed={forget} />}
    </ImageViewerContext>
  )
}
