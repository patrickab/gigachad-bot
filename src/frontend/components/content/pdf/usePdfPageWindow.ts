// Decides which pages of the scrolling PDF viewer are drawn sharply and which only hold a low-res picture (placeholder).
"use client"

import { useCallback, useEffect, useRef, useState, type RefObject } from "react"

/** Pages this close to the visible area are drawn sharply. */
const MOUNT_MARGIN = "200% 0px"
/** Pages this close hold a placeholder. */
const PLACEHOLDER_MARGIN = "1500% 0px"
/** Scrolling must rest this long before a placeholder renders, which would compete with the visible pages. */
const PLACEHOLDER_IDLE_MS = 120

type PageSetUpdate = (update: (previous: ReadonlySet<number>) => ReadonlySet<number>) => void

export interface PdfPageWindow {
  /** Pages to draw sharply. */
  nearPages: ReadonlySet<number>
  /** Pages to hold a placeholder, `nearPages` among them. */
  keepPages: ReadonlySet<number>
  /** Mounted page slots by page number. */
  slotsRef: RefObject<Map<number, HTMLDivElement>>
  registerSlot: (pageNumber: number, slot: HTMLDivElement | null) => void
  onPlaceholderChange: (pageNumber: number, settled: boolean) => void
  /** The one page that renders its placeholder now. */
  activePlaceholderTarget: number | null
  /** To call on every scroll: placeholders wait until scrolling rests. */
  markScrolled: () => void
}

/** The page window of `scrollRef`. Placeholders render one at a time once `ready`, outward from the page of `currentPageRef`. */
export function usePdfPageWindow(scrollRef: RefObject<HTMLDivElement | null>, ready: boolean, currentPageRef: RefObject<number>): PdfPageWindow {
  const [nearPages, setNearPages] = useState<ReadonlySet<number>>(() => new Set())
  const [keepPages, setKeepPages] = useState<ReadonlySet<number>>(() => new Set())
  const [placeholderTarget, setPlaceholderTarget] = useState<number | null>(null)
  const settledPlaceholdersRef = useRef(new Set<number>())
  const lastScrollRef = useRef(0)
  const slotsRef = useRef(new Map<number, HTMLDivElement>())
  const pageObserversRef = useRef<IntersectionObserver[]>([])

  useEffect(() => {
    const scroller = scrollRef.current
    if (!scroller) return
    const observe = (rootMargin: string, setPages: PageSetUpdate) =>
      new IntersectionObserver((entries) => {
        // A hidden scroller (inactive tab) reports nothing visible: its pages stay as they are
        if (!entries[0]?.rootBounds?.height) return
        setPages((previous) => {
          const next = new Set(previous)
          for (const entry of entries) {
            const pageNumber = Number((entry.target as HTMLElement).dataset.pageNumber)
            if (entry.isIntersecting) next.add(pageNumber)
            else next.delete(pageNumber)
          }
          return next
        })
      }, { root: scroller, rootMargin })
    const observers = [observe(MOUNT_MARGIN, setNearPages), observe(PLACEHOLDER_MARGIN, setKeepPages)]
    pageObserversRef.current = observers
    for (const observer of observers) for (const slot of slotsRef.current.values()) observer.observe(slot)
    return () => {
      for (const observer of observers) observer.disconnect()
      pageObserversRef.current = []
    }
  }, [scrollRef])

  const registerSlot = useCallback((pageNumber: number, slot: HTMLDivElement | null) => {
    const previous = slotsRef.current.get(pageNumber)
    if (previous) for (const observer of pageObserversRef.current) observer.unobserve(previous)
    if (slot) {
      slotsRef.current.set(pageNumber, slot)
      for (const observer of pageObserversRef.current) observer.observe(slot)
    } else {
      slotsRef.current.delete(pageNumber)
    }
  }, [])

  const onPlaceholderChange = useCallback((pageNumber: number, settled: boolean) => {
    setPlaceholderTarget((target) => (target === pageNumber ? null : target))
    if (settled) settledPlaceholdersRef.current.add(pageNumber)
    else settledPlaceholdersRef.current.delete(pageNumber)
  }, [])

  const markScrolled = useCallback(() => {
    lastScrollRef.current = performance.now()
  }, [])

  const activePlaceholderTarget = placeholderTarget != null && !nearPages.has(placeholderTarget) && keepPages.has(placeholderTarget) ? placeholderTarget : null

  useEffect(() => {
    if (!ready || activePlaceholderTarget != null) return
    let timer: ReturnType<typeof setTimeout>
    const scheduleNext = (delay: number) => {
      timer = setTimeout(() => {
        const sinceScroll = performance.now() - lastScrollRef.current
        if (sinceScroll < PLACEHOLDER_IDLE_MS) return scheduleNext(PLACEHOLDER_IDLE_MS - sinceScroll)
        let nearest: number | null = null
        for (const page of keepPages) {
          if (nearPages.has(page) || settledPlaceholdersRef.current.has(page)) continue
          if (nearest == null || Math.abs(page - currentPageRef.current) < Math.abs(nearest - currentPageRef.current)) nearest = page
        }
        if (nearest != null) setPlaceholderTarget(nearest)
      }, delay)
    }
    scheduleNext(PLACEHOLDER_IDLE_MS)
    return () => clearTimeout(timer)
  }, [ready, activePlaceholderTarget, nearPages, keepPages, currentPageRef])

  return { nearPages, keepPages, slotsRef, registerSlot, onPlaceholderChange, activePlaceholderTarget, markScrolled }
}
