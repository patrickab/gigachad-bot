// Where a dragged view lands and how strongly the edges pull at it.
import { centerNeeds, MIN_CONTENT_PX, sidebarContentWidth } from "@/components/ui/center"
import { SIDE_CARD_INSET_PX } from "@/components/ui/SidePanel"
import { DEVICE_SETTINGS, readDeviceSetting } from "@/lib/settings/deviceSettings"
import type { SnapRect } from "./openViews"

export const DROP_TARGETS = ["tab", "panel", "sidebar"] as const
export type DropTarget = (typeof DROP_TARGETS)[number]

export const PULL_SPRING = { type: "spring", stiffness: 1600, damping: 68 } as const
/** A little past the place and back. No spring: its long tail would hold the content back from its place. */
export const LANDING = { duration: 0.18, ease: [0.22, 1.12, 0.36, 1] } as const

/** Height of the strip at the top and width of those at the sides that take a window touching them. */
const TAB_ZONE_PX = 54
const SIDE_ZONE_PX = 24
/** The frame starts to stretch this far before a strip and is fully stretched `PULL_LENGTH_PX` later. */
const PULL_BEFORE_PX = 46
const PULL_LENGTH_PX = 62
/** A docked view pulled less far than this springs back. */
const FREE_PX = 28

/** The target `rect` is closest to and how far it reaches into its strip, negative before it. Only an edge dragged outwards by `dx`, `dy` counts. */
function nearestTarget(rect: SnapRect, dx: number, dy: number, hasTab: boolean): { target: DropTarget; depth: number } {
  const reach: [DropTarget, number][] = [
    ["tab", hasTab && dy < 0 ? TAB_ZONE_PX - rect.y : -Infinity],
    ["sidebar", dx < 0 ? SIDE_ZONE_PX - rect.x : -Infinity],
    ["panel", dx > 0 ? rect.x + rect.width - (window.innerWidth - SIDE_ZONE_PX) : -Infinity],
  ]
  const [target, depth] = reach.reduce((best, next) => next[1] > best[1] ? next : best)
  return { target, depth }
}

/** What the edges do to a dragged window: the target it would land on, and which one pulls at it how strongly (0 to 1). */
export function magnetAt(rect: SnapRect, dx: number, dy: number, hasTab: boolean): { target: DropTarget | null; side: DropTarget; pull: number } {
  const { target, depth } = nearestTarget(rect, dx, dy, hasTab)
  const share = Math.min(1, Math.max(0, (depth + PULL_BEFORE_PX) / PULL_LENGTH_PX))
  return { target: depth > 0 ? target : null, side: target, pull: share * share * (3 - 2 * share) }
}

/** Width the left sidebar takes for a docked view: its list width for a tool, and the whole window for content without room beside the center. */
function dockedSidebarWidth(isTool: boolean): number {
  if (isTool) return readDeviceSetting(DEVICE_SETTINGS.sidebarListWidth)
  const { side } = SIDE_CARD_INSET_PX
  const sharedWidth = window.innerWidth - side
  const widestContent = sharedWidth - centerNeeds.get()
  if (widestContent < MIN_CONTENT_PX) return sharedWidth - side
  return sidebarContentWidth(sharedWidth, readDeviceSetting(DEVICE_SETTINGS.sidebarContentShare), widestContent)
}

/** Where a view would land on each target beside the tab in front. */
export function landingPlaces(isTool = false): Record<DropTarget, SnapRect> {
  const { top, bottom, side } = SIDE_CARD_INSET_PX
  // Hidden tabs stay mounted and measure 0
  const main = [...document.querySelectorAll("main")].find((element) => element.getBoundingClientRect().width > 0)
  const area = main?.getBoundingClientRect()
  const openPanel = main?.nextElementSibling?.getBoundingClientRect().width ?? 0
  const panelWidth = openPanel || Math.round((area?.width ?? window.innerWidth) * readDeviceSetting(DEVICE_SETTINGS.filePanelShare))
  const height = window.innerHeight - top - bottom
  const left = (area?.left ?? 0) + side
  return {
    tab: { x: left, y: top, width: window.innerWidth - left - side, height },
    panel: { x: window.innerWidth - side - panelWidth, y: top, width: panelWidth, height },
    sidebar: { x: side, y: top, width: dockedSidebarWidth(isTool), height },
  }
}

/** How far a docked card follows a pull by `dx`, `dy`, null once it pops free. */
export function resistedPull(dx: number, dy: number): { x: number; y: number } | null {
  return Math.hypot(dx, dy) >= FREE_PX ? null : { x: dx * 0.4, y: dy * 0.3 }
}
