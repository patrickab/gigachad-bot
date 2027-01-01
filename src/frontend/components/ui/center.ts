// The room of the center between the two sidebars: it is wide enough to work in, or a sidebar takes its place whole.
// - Left, only content (a document, a canvas) does so: a list would hide what is opened from it
// - Right, whatever the user opened or dragged there
"use client"

import { createStore } from "@/lib/store"

/** What the chat in front needs: its top bar with the model name at its shortest. Measured by that bar, this until there is one. */
export const centerNeeds = createStore(480)
/** Narrowest document or canvas in the left sidebar. */
export const MIN_CONTENT_PX = 320
/** Width of content in the left sidebar: `share` of both, within what fits beside the center. */
export function sidebarContentWidth(sharedWidth: number, share: number, widest: number): number {
  return Math.min(widest, Math.max(MIN_CONTENT_PX, Math.round(sharedWidth * share)))
}
/** Narrowest right panel beside the center. */
export const MIN_PANEL_PX = 390

/** A sidebar that can take the center's place. */
interface CenterCover {
  isCovering: boolean
  /** Take the center's place, or give it back: a sidebar with no room beside the center then collapses. */
  setCovering: (isCovering: boolean) => void
}

/** The left sidebar while it holds content, else null. */
export const leftCover = createStore<CenterCover | null>(null)

/** The side panel of the tab in front, null before there is one. */
export const rightPanel = createStore<CenterCover & {
  /** It shows what the tab itself opened there, e.g. a workbench's editor, not a pinned tab. */
  isOwnerShown: boolean
  /** The tab it shows covers the center by itself, until the user pulls it off. */
  isCentered: boolean
  /** It and the left sidebar belong together and need no bars above them, as the session's diff with its files. */
  isBarless: boolean
  collapse: () => void
} | null>(null)

/** The left sidebar lies open beside the center. A right panel dragged over the center then meets it, and both look like one card. */
export const isSidebarBeside = createStore(false)

/** How much wider the center gets until the left sidebar reaches the place it eases to: negative while that opens, 0 at rest. */
export const centerGrowth = createStore<() => number>(() => 0)

/** Hides a bar of such a view. Touch keeps it: it has no key to close the view with. */
export const BARLESS_CLASS = "not-pointer-coarse:hidden"

/** Bring the center back into view, with `isCenteredKept` not from under a centered tab. Tells whether it was covered. */
export function uncoverCenter({ isCenteredKept = false } = {}): boolean {
  const right = rightPanel.get()
  const isRightKept = isCenteredKept && right?.isCentered
  const covers = [leftCover.get(), isRightKept ? null : right].filter((cover) => cover?.isCovering)
  covers.forEach((cover) => cover?.setCovering(false))
  return covers.length > 0
}

/** Runs when the user pushes the sidebar of this side over the center, in place of covering it. Null: the sidebar covers it. */
export const centerYield = createStore<((side: "left" | "right") => void) | null>(null)

/** Pointer travel past the center's narrowest width at which a sidebar snaps over it, while still held. */
export const SNAP_IN_PX = 24
/** Pointer travel that pulls it off again: longer, so that a snap holds against a trembling hand. */
export const SNAP_OUT_PX = 72
const MAX_STRETCH_PX = 48
const STRETCH_SOFTNESS_PX = 90

/** How far the rubber band gives way to a pull: easily at first, then ever less. */
export function stretched(pulledPx: number): number {
  return MAX_STRETCH_PX * (1 - Math.exp(-Math.max(0, pulledPx) / STRETCH_SOFTNESS_PX))
}

/** While parts glide to new places the sidebars take their widths at once: easing too, they would move the places the parts head for. */
export const isGliding = createStore(false)

/** While the user drags the edge of a sidebar or the seam between document and editor. */
export const isResizing = createStore(false)
