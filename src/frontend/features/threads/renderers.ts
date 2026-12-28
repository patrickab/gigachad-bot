// Where features register their own display of a harness's special messages and of the app's output for people in a thread.
// Importing the registering module registers it.
import type { ReactNode } from "react"
import type { ThreadItem } from "@/lib/client"

export type HarnessItem = Extract<ThreadItem, { kind: "harness" }>
export type UiPartItem = Extract<ThreadItem, { kind: "uiPart" }>

export interface ItemMatch {
  /** Every harness when left out. */
  harness?: string
  type: string
}

/** Draws an item, or answers `next()` for the default display. */
export type ItemRenderer = (item: HarnessItem, next: () => ReactNode) => ReactNode
export type UiPartRenderer = (part: UiPartItem, next: () => ReactNode) => ReactNode

const itemRenderers: { match: ItemMatch; render: ItemRenderer }[] = []
const uiPartRenderers = new Map<string, UiPartRenderer>()

function isMatching(match: ItemMatch, item: HarnessItem): boolean {
  const isHarnessMatching = match.harness === undefined || match.harness === item.harness
  return isHarnessMatching && match.type === item.type
}

/** Render harness items matching `match` with `render`, ahead of every earlier registration. */
export function registerItemRenderer(match: ItemMatch, render: ItemRenderer): void {
  itemRenderers.push({ match, render })
}

/** `item` as its renderer draws it, `fallback()` without one. */
export function renderHarnessItem(item: HarnessItem, fallback: () => ReactNode): ReactNode {
  const registered = itemRenderers.findLast((entry) => isMatching(entry.match, item))
  return registered ? registered.render(item, fallback) : fallback()
}

/** Render the app's own output of `tool` with `render`, in place of an earlier registration. */
export function registerUiPartRenderer(tool: string, render: UiPartRenderer): void {
  uiPartRenderers.set(tool, render)
}

/** `part` as its renderer draws it, `fallback()` without one. */
export function renderUiPart(part: UiPartItem, fallback: () => ReactNode): ReactNode {
  const render = uiPartRenderers.get(part.tool)
  return render ? render(part, fallback) : fallback()
}
