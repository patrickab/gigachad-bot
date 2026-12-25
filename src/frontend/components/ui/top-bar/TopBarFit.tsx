/**
 * What a conversation's top bar tells its controls about the room it has: `TopBar` measures it, the surface provides it,
 * the model dropdown and the context readouts collapse by it.
 * - Also the room the bar takes from the page (`BARRIER_TOP`, `BARRIER_PAD`, `BARRIER_TOP_PX`)
 * - Also the shared clip of boxes scrolling under the bar (`roundedPageClip`): the workbench's PDF pane and the conversation column
 * - Invariant: the PDF pane keeps the default `--radius-2xl` corners; the conversation passes its cards' `--gc-turn-radius`
 */
"use client"

import { createContext, useContext, type ReactNode } from "react"

/**
 * How a conversation bar fits against the chat column it floats over, measured by `TopBar` (`adaptive`):
 * - `left` / `right`: the full model name / context readout would cover the column, so they collapse (the model's icon, the share `15%`)
 * - `card`: even collapsed they would cover it, so the bar becomes a composer-style card above the content and shows everything in full
 */
export interface TopBarFit { left: boolean; right: boolean; card: boolean }

export const NO_TOP_BAR_FIT: TopBarFit = { left: false, right: false, card: false }

/** The surrounding bar's fit; null outside a provider, where controls stay expanded. */
export const TopBarFitContext = createContext<TopBarFit | null>(null)

export function useTopBarFit(): TopBarFit | null {
  return useContext(TopBarFitContext)
}

/**
 * Part of a control that collapses when the bar is short of room (`collapsed`). `TopBar` reads its natural and its current width,
 * so it knows what collapsing would gain without having to expand it first.
 */
export function TopBarExtra({ collapsed, children }: { collapsed: boolean; children: ReactNode }) {
  return <span
    data-extra-outer
    data-collapsed={collapsed}
    className="inline-block max-w-40 overflow-hidden whitespace-pre opacity-100 transition-[max-width,opacity] ease-[cubic-bezier(0.22,1,0.36,1)] motion-reduce:transition-none data-[collapsed=true]:max-w-0 data-[collapsed=true]:opacity-0"
  >
    <span data-extra-inner className="inline-block w-max">{children}</span>
  </span>
}

/**
 * The barrier mode of the top bar: a surface below it starts here, as `top-*`, `pt-*` and in px: the bar's bottom (3.5 + 2.5 rem/4)
 * plus the 14 px gap the bar keeps above itself. Pages keep `PAGE_GUTTER` (the sidebar's 20 px) to the sides and the bottom.
 * The classes stay literals, Tailwind cannot read computed ones.
 */
export const BARRIER_TOP = "top-17"
export const BARRIER_PAD = "pt-17"
export const BARRIER_TOP_PX = 68
export const PAGE_GUTTER = "px-5 pb-5"

/** The look of a page (Neovim, the rendered file) on a barrier surface: rounded, raised, clipping what scrolls inside it. */
export const PAGE_CLASS = "overflow-hidden rounded-2xl bg-page shadow-[var(--shadow-md)]"

/**
 * `clip-path` of a box that pages or cards scroll through beneath the floating top bar: cut to a centered `width` (CSS length)
 * with rounded corners, so what scrolls past the box's top edge vanishes behind a rounded edge. Shared by the workbench's rendered
 * pane and the conversation column, so both look the same; `roundBottom` false keeps the bottom corners square, `radius` matches
 * the corners to what scrolls through (the conversation's cards).
 */
export function roundedPageClip(width: string, { roundBottom = true, radius = "var(--radius-2xl)" }: { roundBottom?: boolean; radius?: string } = {}): string {
  const corners = roundBottom ? radius : `${radius} ${radius} 0 0`
  return `inset(0 max(0px, calc((100% - ${width}) / 2)) round ${corners})`
}
