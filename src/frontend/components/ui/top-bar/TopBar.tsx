// The app's single-row bar floating over a workspace, and the containers for its controls.
"use client"

import { useContext, useEffect, useEffectEvent, useRef, type ReactNode, type Ref, type RefObject } from "react"
import { centerNeeds, MIN_CONTENT_PX } from "@/components/ui/center"
import { NO_TOP_BAR_FIT, TopBarFitContext, type TopBarFit } from "@/components/ui/top-bar/TopBarFit"

/** The bar's `px-3`. */
const BAR_PADDING_PX = 12

function widthOf(element: Element): number {
  return element.getBoundingClientRect().width
}

/** A group's `gap-3`. */
const GROUP_GAP_PX = 12

/** A group's width with its `TopBarExtra` parts collapsed and in full, whichever it shows now, without the controls marked `fitIgnore`. */
function groupWidths(group: Element): { collapsed: number; full: number } {
  let visible = 0
  let natural = 0
  let ignored = 0
  for (const outer of group.querySelectorAll("[data-extra-outer]")) {
    // Negative where the part's fading end lies in the padding of its pill
    const margin = parseFloat(getComputedStyle(outer).marginRight) || 0
    visible += widthOf(outer) + margin
    natural += widthOf(outer.querySelector("[data-extra-inner]") ?? outer) + margin
  }
  for (const hidden of group.querySelectorAll("[data-fit-ignore]")) {
    const width = widthOf(hidden)
    if (width > 0) ignored += width + GROUP_GAP_PX
  }
  const width = widthOf(group) - visible - ignored
  return { collapsed: width, full: width + natural }
}

/** The shortest model name where the bar shows no context use yet. */
const SHORTEST_NAME_PX = 100

/** `widths` side by side in `row`. */
function rowWidth(row: Element, widths: number[]): number {
  const gap = parseFloat(getComputedStyle(row).columnGap) || 0
  return widths.reduce((sum, width) => sum + width, gap * Math.max(0, widths.length - 1))
}

/** Keeps `element` from getting narrower than `width`, null: no longer. */
function keepWide(element: Element, width: number | null) {
  if (element instanceof HTMLElement) element.style.minWidth = width === null ? "" : `${width}px`
}

/**
 * Keeps the control that may shrink at least as wide as the context use, and returns the width the bar then needs.
 *
 * It is kept only while its name takes that width. A box wider than what it holds would be measured as what the controls need:
 * collapsing them would then not help the bar, which would switch to and fro between two fits.
 */
function fitShrinking(header: HTMLElement, isNameCollapsed: boolean): number {
  const usage = header.querySelector("[data-context-usage]")
  const shortestName = usage ? groupWidths(usage).full : SHORTEST_NAME_PX
  const leastWidths = [...header.children].map((group) => {
    const controls = [...group.children].filter((control) => getComputedStyle(control).display !== "none")
    const shrinking = controls.find((control) => control.hasAttribute("data-can-shrink"))
    if (!shrinking) {
      // The control it was kept wide for may have left the bar
      keepWide(group, null)
      return rowWidth(group, controls.map((control) => groupWidths(control).full))
    }

    // Not the control itself, which may still be kept as wide as a longer name took
    const name = shrinking.firstElementChild ?? shrinking
    const leastName = Math.min(groupWidths(name).full, shortestName)
    const least = rowWidth(group, controls.map((control) => control === shrinking ? leastName : groupWidths(control).full))
    // A pixel less: kept at that width, a browser lays it out a fraction narrower on a scaled screen
    const isNameUnfolded = !isNameCollapsed && widthOf(name) > leastName - 1
    keepWide(shrinking, isNameUnfolded ? leastName : null)
    keepWide(group, isNameUnfolded ? least : null)
    return least
  })
  return Math.ceil(rowWidth(header, leastWidths)) + 2 * BAR_PADDING_PX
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
  const report = useEffectEvent((fit: TopBarFit) => onFit?.(fit))
  useEffect(() => {
    const headerEl = header.current
    const leftEl = left.current
    const rightEl = right.current
    if (!headerEl || !leftEl || !rightEl) return
    const publish = (next: TopBarFit) => {
      const prev = last.current
      if (prev.left === next.left && prev.right === next.right && prev.card === next.card) return
      last.current = next
      report(next)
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
      // A hidden tab keeps its fit: it holds again when the tab comes back
      if (widthOf(headerEl!) === 0) return
      const main = headerEl!.closest("main")
      watch(main)
      if (main) watch(visibleCard(main))
      for (const inner of headerEl!.querySelectorAll("[data-extra-inner]")) watch(inner)
      const fit = measureFit(headerEl!, leftEl!, rightEl!)
      publish(fit)
      const neededWidth = fitShrinking(headerEl!, fit.left)
      if (isShown) centerNeeds.set(Math.max(MIN_CONTENT_PX, neededWidth))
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
 * - `center` stays in the middle until a side outgrows its half. The bar is a size container, so a caller can hide controls in a narrow one
 * - `adaptive`, a chat's bar: measured against the turn cards under it it reports the `TopBarFit` to `onFit`, which the caller provides as `TopBarFitContext`.
 *   In front it also says what room the chat needs (`centerNeeds`)
 */
export function TopBar({ left, center, right, adaptive = false, isShown = true, onFit }: {
  left?: ReactNode
  center?: ReactNode
  right?: ReactNode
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
  if (center === undefined) return <header ref={headerRef} data-fit={state} className={`${bar} @container flex justify-between gap-3`}>
    <div ref={leftRef} className="relative z-10 flex min-w-0 items-center gap-3">{left}</div>
    <div ref={rightRef} className="relative z-10 flex shrink-0 items-center justify-end gap-3">{right}</div>
  </header>
  return <header ref={headerRef} data-fit={state} className={`${bar} @container grid grid-cols-[1fr_auto_1fr] gap-x-1.5`}>
    <div ref={leftRef} className="relative z-10 flex items-center gap-3 @max-[620px]:gap-1.5">{left}</div>
    <div className="relative z-10 flex items-center gap-3">{center}</div>
    <div ref={rightRef} className="relative z-10 flex items-center justify-end gap-3 @max-[620px]:gap-1.5">{right}</div>
  </header>
}

/** A solid pill around selectors and readouts, hidden when empty. It keeps its size in a narrow bar unless it `canShrink`, which one per bar may. */
export function TopBarPill({ children, ref, canShrink = false }: { children?: ReactNode; ref?: Ref<HTMLDivElement>; canShrink?: boolean }) {
  return <div ref={ref} data-can-shrink={canShrink || undefined} className="pointer-events-auto relative flex h-8.5 shrink-0 items-center data-can-shrink:min-w-0 data-can-shrink:shrink gap-1 rounded-full bg-surface-elevated shadow-[var(--shadow-topbar),var(--inner-highlight)] group-data-[fit=card]/topbar:shadow-[var(--shadow-sm)] empty:hidden">
    {children}
  </div>
}

/** Holds icon buttons without a backing, hidden when empty. With `fitIgnore` an adaptive bar does not count its room, for a control invisible until hovered: a narrow bar drops it. */
export function TopBarTransparent({ children, ref, fitIgnore = false }: { children?: ReactNode; ref?: Ref<HTMLDivElement>; fitIgnore?: boolean }) {
  return <div ref={ref} data-fit-ignore={fitIgnore || undefined} className={`pointer-events-auto flex shrink-0 items-center empty:hidden ${fitIgnore ? "@max-[620px]:hidden" : ""}`}>{children}</div>
}
