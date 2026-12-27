/**
 * The floating single-row top bar and its control containers (`TopBarPill`, `TopBarTransparent`).
 * - `adaptive` measures the bar's left/right groups against the chat column's cards and reports a `TopBarFit`
 * - Invariant: the fit is measured from the main area's edges and collapsed widths, so it does not depend on the current fit
 */
"use client"

import { useContext, useEffect, useRef, type ReactNode, type Ref, type RefObject } from "react"
import { NO_TOP_BAR_FIT, TopBarFitContext, type TopBarFit } from "@/components/ui/top-bar/TopBarFit"

/** Horizontal padding (`px-3`) of the bar, where the left group starts and the right group ends. */
const BAR_PADDING_PX = 12

function widthOf(element: Element): number {
  return element.getBoundingClientRect().width
}

/** Gap between the items of a group (`gap-3`). */
const GROUP_GAP_PX = 12

/**
 * A group's width with its collapsible parts collapsed and in full. Parts marked `data-fit-ignore` (a control that is
 * invisible until hovered, like the wide mode toggle) and their gap are left out: they cover nothing the reader sees.
 */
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

/** The first turn card of the conversation under the bar that is on screen; the turns share one column, so its edges are all their edges. */
function visibleCard(main: Element): Element | undefined {
  return [...main.querySelectorAll("[data-turn-key] > .gc-turn")].find((card) => widthOf(card) > 0)
}

/**
 * Fit of the bar's groups against the cards under it, measured from the main area's edges so it does not depend on the current fit.
 * The cards' own edges count, not the column box around them, which can reach further out than the cards.
 */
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

/** Reports the bar's fit to `onFit` whenever the bar, the main area or a collapsible part changes size, and whenever the main area's content changes (cards and controls arrive later). */
function useBarFit(enabled: boolean, onFit: ((fit: TopBarFit) => void) | undefined, header: RefObject<HTMLElement | null>, left: RefObject<HTMLElement | null>, right: RefObject<HTMLElement | null>) {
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
    // Controls arrive later through portals and the cards when their chat mounts, neither resizes anything the observer watches.
    // One measurement per frame, a streaming answer mutates the main area all the time. A settled one follows, since a card
    // that glides or fades in has not reached its place when it mounts.
    let frame = 0
    let settle = 0
    const schedule = () => {
      clearTimeout(settle)
      settle = window.setTimeout(measure, 400)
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
      clearTimeout(settle)
      observer.disconnect()
      mutations.disconnect()
      main?.removeEventListener("transitionend", schedule)
      main?.removeEventListener("animationend", schedule)
      window.removeEventListener("resize", schedule)
    }
  }, [enabled, header, left, right])
}

/** Single-row app toolbar floating over the workspace, so content scrolls on underneath it.
 *
 * Wrap every control in one of two containers:
 * - `TopBarPill` -> solid page-colored pill, for selectors and readouts (model, reasoning, tokens)
 * - `TopBarTransparent` -> no backing, for icon toggles (sidebar expanders, wide mode)
 *
 * Examples
 * --------
 * >>> <TopBar
 * ...   left={<>
 * ...     <TopBarTransparent>{sidebarToggle}</TopBarTransparent>
 * ...     <TopBarPill><ModelDropdown … /></TopBarPill>
 * ...   </>}
 * ...   right={<TopBarPill><ChatContextUsage … /></TopBarPill>}
 * ... />
 *
 * `center` sits in the middle of the bar between two equal side columns, so it stays centered and the left and right items
 * keep their places. Only when a side outgrows its half does the middle move over. Such a bar is a size container: below 620 px its
 * gaps tighten, and its caller hides what can be spared (`@max-[620px]:hidden`), so nothing overlaps beside an open side panel.
 *
 * `adaptive` (a conversation's bar) fits the bar against the cards under it, see `TopBarFit`, and reports it to `onFit`:
 * 1. Nothing covers the column: the bar floats as it is.
 * 2. Names would: the model name and the context collapse and the pills get a brighter fill (`data-fit="compact"`).
 * 3. Even collapsed they would: the bar keeps only its pills, in full and without a card behind them (`data-fit="card"`).
 *    The surface below starts under the bar and the column clips its cards there with an edge rounded like their corners, so nothing scrolls under the controls.
 */
export function TopBar({ left, center, right, raised = false, adaptive = false, isShown = true, onFit }: {
  left?: ReactNode
  center?: ReactNode
  right?: ReactNode
  raised?: boolean
  adaptive?: boolean
  /** Whether its tab is the one on screen: that bar is the CSS anchor `--top-bar`, which the find bar hangs below. */
  isShown?: boolean
  onFit?: (fit: TopBarFit) => void
}) {
  const headerRef = useRef<HTMLElement>(null)
  const leftRef = useRef<HTMLDivElement>(null)
  const rightRef = useRef<HTMLDivElement>(null)
  useBarFit(adaptive, onFit, headerRef, leftRef, rightRef)
  const fit = useContext(TopBarFitContext) ?? NO_TOP_BAR_FIT
  const state = fit.card ? "card" : fit.left || fit.right ? "compact" : "full"
  // The bar ignores pointer events so clicks between controls reach the content beneath.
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

/**
 * Group controls on a raised surface: the composer's fill and depth, no outline. Hidden when empty. `ref` serves as a portal slot.
 */
export function TopBarPill({ children, ref }: { children?: ReactNode; ref?: Ref<HTMLDivElement>; raised?: boolean }) {
  return <div ref={ref} className="pointer-events-auto relative flex h-8.5 min-w-0 items-center gap-1 rounded-full bg-surface-elevated shadow-[var(--shadow-topbar),var(--inner-highlight)] group-data-[fit=card]/topbar:shadow-[var(--shadow-sm)] empty:hidden">
    {children}
  </div>
}

/** Place a control straight on the content without a backing. Hidden when empty. `ref` serves as a portal slot. `fitIgnore` marks one that is invisible until hovered, so `TopBar` does not count its room. */
export function TopBarTransparent({ children, ref, fitIgnore = false }: { children?: ReactNode; ref?: Ref<HTMLDivElement>; fitIgnore?: boolean }) {
  return <div ref={ref} data-fit-ignore={fitIgnore || undefined} className="pointer-events-auto flex items-center empty:hidden">{children}</div>
}
