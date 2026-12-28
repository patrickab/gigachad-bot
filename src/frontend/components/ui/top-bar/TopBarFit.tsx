// How a top bar and the page below it share the room: which controls collapse, where the page starts and how it is clipped under the bar.
"use client"

import { createContext, useContext, type ReactNode } from "react"

/**
 * What of a bar would cover the chat column under it.
 *
 * - `left`, `right`: that side in full, so it collapses
 * - `card`: a side even collapsed, so the bar shows everything in full and the page starts below it
 */
export interface TopBarFit { left: boolean; right: boolean; card: boolean }

export const NO_TOP_BAR_FIT: TopBarFit = { left: false, right: false, card: false }

/** The surrounding bar's fit; null outside a bar, where controls stay expanded. */
export const TopBarFitContext = createContext<TopBarFit | null>(null)

export function useTopBarFit(): TopBarFit | null {
  return useContext(TopBarFitContext)
}

/** Part of a control that collapses when the bar is short of room. */
export function TopBarExtra({ collapsed, children }: { collapsed: boolean; children: ReactNode }) {
  return <span
    data-extra-outer
    data-collapsed={collapsed}
    className="inline-block max-w-40 overflow-hidden whitespace-pre opacity-100 transition-[max-width,opacity] ease-[cubic-bezier(0.22,1,0.36,1)] motion-reduce:transition-none data-[collapsed=true]:max-w-0 data-[collapsed=true]:opacity-0"
  >
    <span data-extra-inner className="inline-block w-max">{children}</span>
  </span>
}

/** Where a page below the bar starts, as `top-*`, `pt-*` and in px. Literals, since Tailwind cannot read computed classes. */
export const BARRIER_TOP = "top-17"
export const BARRIER_PAD = "pt-17"
export const BARRIER_TOP_PX = 68
export const PAGE_GUTTER = "px-5 pb-5"

export const PAGE_CLASS = "overflow-hidden rounded-2xl bg-page shadow-[var(--shadow-md)]"

/** `clip-path` that cuts a box to a centered `width` (CSS length) with rounded corners. */
export function roundedPageClip(width: string, { roundBottom = true, radius = "var(--radius-2xl)" }: { roundBottom?: boolean; radius?: string } = {}): string {
  const corners = roundBottom ? radius : `${radius} ${radius} 0 0`
  return `inset(0 max(0px, calc((100% - ${width}) / 2)) round ${corners})`
}
