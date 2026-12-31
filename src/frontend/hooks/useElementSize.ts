// The size of an element on the page, followed as it changes.
"use client"

import { useLayoutEffect, useState, type RefObject } from "react"
import { flushSync } from "react-dom"

type Size = { width: number; height: number }

const ZERO_SIZE: Size = { width: 0, height: 0 }

/**
 * Rounded size of an element, `initial` until it is measured; a render with the new size shows in the same frame as the resize.
 * `keepsWhileHidden`: an element taken out of layout, e.g. with its tab, keeps its last size, so neither hiding nor showing it renders.
 */
export function useElementSize(ref: RefObject<HTMLElement | null> | HTMLElement | null, initial: Size = ZERO_SIZE, { keepsWhileHidden = false } = {}): Size {
  const [size, setSize] = useState(initial)
  useLayoutEffect(() => {
    const element = ref instanceof HTMLElement || ref === null ? ref : ref.current
    if (!element) return
    const update = (width: number, height: number) => {
      const next = { width: Math.round(width), height: Math.round(height) }
      const isHidden = next.width === 0 && next.height === 0
      if (keepsWhileHidden && isHidden) return
      setSize((current) => current.width === next.width && current.height === next.height ? current : next)
    }
    update(element.offsetWidth, element.offsetHeight)
    const observer = new ResizeObserver(([entry]) => {
      // Synchronous: a layout derived from the size would else be one frame late
      if (entry) flushSync(() => update(entry.contentRect.width, entry.contentRect.height))
    })
    observer.observe(element)
    return () => observer.disconnect()
  }, [ref, keepsWhileHidden])
  return size
}
