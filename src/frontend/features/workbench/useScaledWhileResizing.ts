// Keeps a drag smooth: a part of the workbench is only scaled while its place changes size, and laid out anew once on release.
"use client"

import { useLayoutEffect, type RefObject } from "react"
import { isResizing } from "@/components/ui/center"

/** The height a scaled part needs to fill its place, for content that scrolls. Unset while nothing is dragged. */
export const FILLED_HEIGHT = "--filled-height"

/** Hold `box` at its size during a drag and scale it to its parent's width. Neither the PDF nor Neovim's grid sees the sizes in between. */
export function useScaledWhileResizing(box: RefObject<HTMLElement | null>, isEnabled: boolean) {
  useLayoutEffect(() => {
    const part = box.current
    const place = part?.parentElement
    if (!part || !place || !isEnabled) return
    let observer: ResizeObserver | null = null
    const release = () => {
      observer?.disconnect()
      observer = null
      delete part.dataset.scaled
      for (const property of ["flex", "width", "height", "transform", "transform-origin", "will-change", FILLED_HEIGHT]) part.style.removeProperty(property)
    }
    const hold = () => {
      const { offsetWidth: width, offsetHeight: height } = part
      if (width === 0) return
      part.dataset.scaled = ""
      Object.assign(part.style, { flex: "none", width: `${width}px`, height: `${height}px`, transformOrigin: "0 0", willChange: "transform" })
      observer = new ResizeObserver(() => {
        const scale = place.clientWidth / width
        if (scale === 0) return
        part.style.transform = `scale(${scale})`
        part.style.setProperty(FILLED_HEIGHT, `${height / scale}px`)
      })
      observer.observe(place)
    }
    const unsubscribe = isResizing.subscribe(() => {
      release()
      if (isResizing.get()) hold()
    })
    return () => {
      unsubscribe()
      release()
    }
  }, [box, isEnabled])
}
