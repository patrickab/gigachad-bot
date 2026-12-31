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
  const endScrollTopRef = useRef(0)

  /** Scroll to the end for a reader who is there; call it in a layout effect of the content. */
  const followBottom = useCallback(() => {
    const scroller = scrollerRef.current
    if (!scroller || !isFollowingRef.current) return
    scroller.scrollTop = scroller.scrollHeight
    endScrollTopRef.current = scroller.scrollTop
  }, [])

  /** Whether the reader moved the view up from the end: content that grows by itself leaves `scrollTop` where it was. */
  const isScrolledUp = useCallback(({ scrollHeight, scrollTop, clientHeight }: HTMLElement) =>
    scrollHeight - scrollTop - clientHeight > 1 && endScrollTopRef.current - scrollTop > 1, [])

  /** Call it on every scroll. */
  const trackReader = useCallback((scroller: HTMLElement) => {
    const distanceFromEnd = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight
    const wasFollowing = isFollowingRef.current
    // A scroll event may arrive after the content has grown again
    isFollowingRef.current = distanceFromEnd < BOTTOM_SLACK_PX || (wasFollowing && !isScrolledUp(scroller))
    // The end, not the reader's place: one who came to rest just above it still counts as scrolled up
    if (distanceFromEnd <= 1 || !wasFollowing) endScrollTopRef.current = scroller.scrollHeight - scroller.clientHeight
  }, [isScrolledUp])

  // Content gets its real height only once drawn, and the keyboard or a growing message field shrinks the view: both would
  // leave the newest line behind
  useEffect(() => {
    const [scroller, list] = [scrollerRef.current, listRef.current]
    if (!scroller || !list) return
    const observer = new ResizeObserver(followBottom)
    observer.observe(scroller)
    observer.observe(list)
    return () => observer.disconnect()
  }, [followBottom])

  return { scrollerRef, listRef, isFollowingRef, followBottom, isScrolledUp, trackReader }
}
