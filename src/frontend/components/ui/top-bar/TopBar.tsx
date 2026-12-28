// The app's single-row bar floating over a workspace, and the containers for its controls.
"use client"

import { useContext, useEffect, useRef, type ReactNode, type Ref, type RefObject } from "react"
import { NO_TOP_BAR_FIT, TopBarFitContext, type TopBarFit } from "@/components/ui/top-bar/TopBarFit"

/** The bar's `px-3`. */
const BAR_PADDING_PX = 12

function widthOf(element: Element): number {
  return element.getBoundingClientRect().width
}

/** A group's `gap-3`. */
const GROUP_GAP_PX = 12

/** A group's width with its `TopBarExtra` parts collapsed and in full, without the controls marked `fitIgnore`. */
function groupWidths(group: HTMLElement): { collapsed: number; full: number } {
  let visible = 0
  let natural = 0
  let ignored = 0
  for (const outer of group.querySelectorAll("[data-extra-outer]")) {
    visible += widthOf(outer)
    natural += widthOf(outer.querySelector("[data-extra-inner]") ?? outer)
  }
  for (const hidden of group.querySelectorAll("[data-fit-ignore]")) {
    const width = widthOf(hidden)
    if (width > 0) ignored += width + GROUP_GAP_PX
  }
  const width = widthOf(group) - visible - ignored
  return { collapsed: width, full: width + natural }
}

/** The first shown turn card under the bar; all cards share its left and right edge. */
function visibleCard(main: Element): Element | undefined {
  return [...main.querySelectorAll("[data-turn-key] > .gc-turn")].find((card) => widthOf(card) > 0)
}

/** The bar's fit against the cards under it, whatever fit it shows now. */
function measureFit(header: HTMLElement, left: HTMLElement, right: HTMLElement): TopBarFit {
  const main = header.closest("main")
  const card = main && visibleCard(main)
  if (!main || !card) return NO_TOP_BAR_FIT
  const area = main.getBoundingClientRect()
  const cardBox = card.getBoundingClientRect()
  const start = area.left + BAR_PADDING_PX
  const end = area.right - BAR_PADDING_PX
  const l = groupWidths(left)
  const r = groupWidths(right)
  const coversLeft = (width: number) => start + width > cardBox.left
  const coversRight = (width: number) => end - width < cardBox.right
  const covered = coversLeft(l.collapsed) || coversRight(r.collapsed)
  return { card: covered, left: !covered && coversLeft(l.full), right: !covered && coversRight(r.full) }
}

/** Reports the bar's fit to `onFit` whenever it changes. */
function useBarFit(enabled: boolean, isShown: boolean, onFit: ((fit: TopBarFit) => void) | undefined, header: RefObject<HTMLElement | null>, left: RefObject<HTMLElement | null>, right: RefObject<HTMLElement | null>) {
  const last = useRef<TopBarFit>(NO_TOP_BAR_FIT)
  const report = useRef(onFit)
  useEffect(() => {
    report.current = onFit
  }, [onFit])
  useEffect(() => {
    const headerEl = header.current
    const leftEl = left.current
    const rightEl = right.current
    if (!headerEl || !leftEl || !rightEl) return
    const publish = (next: TopBarFit) => {
      const prev = last.current
      if (prev.left === next.left && prev.right === next.right && prev.card === next.card) return
      last.current = next
      report.current?.(next)
    }
    if (!enabled) {
      publish(NO_TOP_BAR_FIT)
      return
    }
    const watched = new Set<Element>()
    const observer = new ResizeObserver(() => measure())
    const watch = (element: Element | null | undefined) => {
      if (!element || watched.has(element)) return
      watched.add(element)
      observer.observe(element)
    }
    function measure() {
      const main = headerEl!.closest("main")
      watch(main)
      if (main) watch(visibleCard(main))
      for (const inner of headerEl!.querySelectorAll("[data-extra-inner]")) watch(inner)
      publish(measureFit(headerEl!, leftEl!, rightEl!))
    }
    for (const element of [headerEl, leftEl, rightEl]) watch(element)
    // Cards and controls that arrive later resize nothing the observer watches
    let frame = 0
    const schedule = () => {
      if (frame) return
      frame = requestAnimationFrame(() => {
        frame = 0
        measure()
      })
    }
    const mutations = new MutationObserver(schedule)
    const main = headerEl.closest("main")
    mutations.observe(main ?? headerEl, { childList: true, subtree: true })
    main?.addEventListener("transitionend", schedule)
    main?.addEventListener("animationend", schedule)
    window.addEventListener("resize", schedule)
    measure()
    return () => {
      cancelAnimationFrame(frame)
      observer.disconnect()
      mutations.disconnect()
      main?.removeEventListener("transitionend", schedule)
      main?.removeEventListener("animationend", schedule)
      window.removeEventListener("resize", schedule)
    }
    // `isShown`: measured in the tab switcher's scaled preview, the fit would be off once the tab comes to the front
  }, [enabled, isShown, header, left, right])
}

/**
 * A toolbar floating over the workspace, whose content scrolls on underneath. Every control lies in a `TopBarPill` or a `TopBarTransparent`.
 *
 * - `center` stays in the middle until a side outgrows its half. Such a bar is a size container, so a caller can hide controls in a narrow one
 * - `adaptive` measures the bar against the turn cards under it and reports the `TopBarFit` to `onFit`; the caller provides it as `TopBarFitContext`
 */
export function TopBar({ left, center, right, raised = false, adaptive = false, isShown = true, onFit }: {
  left?: ReactNode
  center?: ReactNode
  right?: ReactNode
  raised?: boolean
  adaptive?: boolean
  /** Whether its tab is in front: that bar is the CSS anchor `--top-bar`. */
  isShown?: boolean
  onFit?: (fit: TopBarFit) => void
}) {
  const headerRef = useRef<HTMLElement>(null)
  const leftRef = useRef<HTMLDivElement>(null)
  const rightRef = useRef<HTMLDivElement>(null)
  useBarFit(adaptive, isShown, onFit, headerRef, leftRef, rightRef)
  const fit = useContext(TopBarFitContext) ?? NO_TOP_BAR_FIT
  const state = fit.card ? "card" : fit.left || fit.right ? "compact" : "full"
  // Clicks between the controls reach the content beneath
  const bar = `group/topbar pointer-events-none absolute inset-x-0 top-3.5 z-40 h-10 items-center px-3 ${isShown ? "[anchor-name:--top-bar]" : ""}`
  if (center === undefined) return <header ref={headerRef} data-raised={raised} data-fit={state} className={`${bar} flex justify-between gap-3`}>
    <div ref={leftRef} className="relative z-10 flex min-w-0 items-center gap-3">{left}</div>
    <div ref={rightRef} className="relative z-10 flex shrink-0 items-center justify-end gap-3">{right}</div>
  </header>
  return <header ref={headerRef} data-raised={raised} data-fit={state} className={`${bar} @container grid grid-cols-[1fr_auto_1fr] gap-x-1.5`}>
    <div ref={leftRef} className="relative z-10 flex items-center gap-3 @max-[620px]:gap-1.5">{left}</div>
    <div className="relative z-10 flex items-center gap-3">{center}</div>
    <div ref={rightRef} className="relative z-10 flex items-center justify-end gap-3 @max-[620px]:gap-1.5">{right}</div>
  </header>
}

/** A solid pill around selectors and readouts, hidden when empty. */
export function TopBarPill({ children, ref }: { children?: ReactNode; ref?: Ref<HTMLDivElement>; raised?: boolean }) {
  return <div ref={ref} className="pointer-events-auto relative flex h-8.5 min-w-0 items-center gap-1 rounded-full bg-surface-elevated shadow-[var(--shadow-topbar),var(--inner-highlight)] group-data-[fit=card]/topbar:shadow-[var(--shadow-sm)] empty:hidden">
    {children}
  </div>
}

/** Holds icon buttons without a backing, hidden when empty. With `fitIgnore` an adaptive bar does not count its room, for a control invisible until hovered. */
export function TopBarTransparent({ children, ref, fitIgnore = false }: { children?: ReactNode; ref?: Ref<HTMLDivElement>; fitIgnore?: boolean }) {
  return <div ref={ref} data-fit-ignore={fitIgnore || undefined} className="pointer-events-auto flex items-center empty:hidden">{children}</div>
}
