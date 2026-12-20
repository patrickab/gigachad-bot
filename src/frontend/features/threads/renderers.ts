// The thread view's extension point for harness items (contract thread-view-docked): native React UI for a harness-specific item
// (e.g. Pi's `custom/<customType>` extension messages), replacing Pi's `registerMessageRenderer` once every view renders threads.
// - A match without `harness` matches every harness; the last matching registration wins
// - A renderer passes an item on by returning `next()`, the caller's default rendering
// - Registrations are side effects of importing the registering module (e.g. `features/pi` registers Pi's cards)
import type { ReactNode } from "react"
import type { ThreadItem } from "./types"

export type HarnessItem = Extract<ThreadItem, { kind: "harness" }>

export interface ItemMatch {
  harness?: string
  type: string
}

export type ItemRenderer = (item: HarnessItem, next: () => ReactNode) => ReactNode

const itemRenderers: { match: ItemMatch; render: ItemRenderer }[] = []

function isMatching(match: ItemMatch, item: HarnessItem): boolean {
  const isHarnessMatching = match.harness === undefined || match.harness === item.harness
  return isHarnessMatching && match.type === item.type
}

/** Render harness items matching `match` with `render`, ahead of every earlier registration. */
export function registerItemRenderer(match: ItemMatch, render: ItemRenderer): void {
  itemRenderers.push({ match, render })
}

/** `item` through the last renderer matching it, which gets `fallback` as `next`; `fallback()` without one. */
export function renderHarnessItem(item: HarnessItem, fallback: () => ReactNode): ReactNode {
  const registered = itemRenderers.findLast((entry) => isMatching(entry.match, item))
  return registered ? registered.render(item, fallback) : fallback()
}
