"use client"

import { useLayoutEffect, useState, type RefObject } from "react"
import { flushSync } from "react-dom"

type Size = { width: number; height: number }

const ZERO_SIZE: Size = { width: 0, height: 0 }

/**
 * Rounded rendered size of the element mounted in `ref`, measured before paint and tracked with a `ResizeObserver`; `initial` until the first measurement.
 * A resize commits synchronously (`flushSync`) inside the observer callback, which runs before paint: layouts derived from the size (the composer dock's lift) never show one frame stale, e.g. while zooming.
 * `ref` may also be the element itself, from a callback ref kept in state.
 */
export function useElementSize(ref: RefObject<HTMLElement | null> | HTMLElement | null, initial: Size = ZERO_SIZE): Size {
  const [size, setSize] = useState(initial)
  useLayoutEffect(() => {
    const element = ref instanceof HTMLElement || ref === null ? ref : ref.current
    if (!element) return
    const update = (width: number, height: number) => {
      const next = { width: Math.round(width), height: Math.round(height) }
      setSize((current) => current.width === next.width && current.height === next.height ? current : next)
    }
    update(element.offsetWidth, element.offsetHeight)
    if (typeof ResizeObserver === "undefined") return
    const observer = new ResizeObserver(([entry]) => {
      if (entry) flushSync(() => update(entry.contentRect.width, entry.contentRect.height))
    })
    observer.observe(element)
    return () => observer.disconnect()
  }, [ref])
  return size
}
