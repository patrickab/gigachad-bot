// Keeps a scrolling conversation at its newest line while the reader is there; scrolled up, the view stays put.
"use client"

import { useCallback, useEffect, useRef } from "react"

/** How close to the bottom still counts as reading the newest line. */
const BOTTOM_SLACK_PX = 48

/** Give `scrollerRef` to the scrolling element and `listRef` to its content. */
export function useFollowBottom() {
  const scrollerRef = useRef<HTMLDivElement>(null)
  const listRef = useRef<HTMLOListElement>(null)
  const isFollowingRef = useRef(true)

  /** Scroll to the end for a reader who is there; call it in a layout effect of the content. */
  const followBottom = useCallback(() => {
    const scroller = scrollerRef.current
    if (scroller && isFollowingRef.current) scroller.scrollTop = scroller.scrollHeight
  }, [])

  /** Call it on every scroll. */
  const trackReader = useCallback(({ scrollHeight, scrollTop, clientHeight }: HTMLElement) => {
    isFollowingRef.current = scrollHeight - scrollTop - clientHeight < BOTTOM_SLACK_PX
  }, [])

  // Content gets its real height only once drawn, and the keyboard or a growing message field shrinks the view: both would
  // leave the newest line behind
  useEffect(() => {
    const [scroller, list] = [scrollerRef.current, listRef.current]
    if (!scroller || !list || typeof ResizeObserver === "undefined") return
    const observer = new ResizeObserver(followBottom)
    observer.observe(scroller)
    observer.observe(list)
    return () => observer.disconnect()
  }, [followBottom])

  return { scrollerRef, listRef, isFollowingRef, followBottom, trackReader }
}
