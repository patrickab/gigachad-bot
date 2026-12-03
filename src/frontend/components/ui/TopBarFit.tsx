"use client"

/**
 * What a conversation's top bar tells its controls about the room it has: `TopBar` (features/navigation) measures it and provides it,
 * the model dropdown and the context readouts collapse by it. Lives here so features use it without depending on navigation.
 */
import { createContext, useContext, type ReactNode } from "react"

/**
 * How a conversation bar fits against the chat column it floats over, measured by `TopBar` (`adaptive`):
 * - `left` / `right`: the full model name / context readout would cover the column, so they collapse (the model's icon, the share `15%`)
 * - `card`: even collapsed they would cover it, so the bar becomes a composer-style card above the content and shows everything in full
 */
export interface TopBarFit { left: boolean; right: boolean; card: boolean }

export const NO_TOP_BAR_FIT: TopBarFit = { left: false, right: false, card: false }

/** The surrounding bar's fit; null outside a provider, where controls decide for themselves. */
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
    className="inline-block max-w-40 overflow-hidden whitespace-pre opacity-100 transition-[max-width,opacity] duration-250 ease-[cubic-bezier(0.22,1,0.36,1)] motion-reduce:transition-none data-[collapsed=true]:max-w-0 data-[collapsed=true]:opacity-0"
  >
    <span data-extra-inner className="inline-block w-max">{children}</span>
  </span>
}
