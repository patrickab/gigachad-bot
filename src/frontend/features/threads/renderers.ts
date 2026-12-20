// The thread view's extension points for harness items (contract thread-view-docked): native React UI for a harness-specific item
// (e.g. Pi's `custom/<customType>` extension messages), replacing Pi's `registerMessageRenderer` once every view renders threads;
// and for UI-only parts (gigachad's output for people, e.g. the `shell` part of a `!` run), by the part's tool name.
// - A match without `harness` matches every harness; the last matching registration wins
// - A renderer passes an item on by returning `next()`, the caller's default rendering
// - Registrations are side effects of importing the registering module (e.g. `features/pi` registers Pi's cards)
import type { ReactNode } from "react"
import type { ThreadItem } from "@/lib/client"

export type HarnessItem = Extract<ThreadItem, { kind: "harness" }>
export type UiPartItem = Extract<ThreadItem, { kind: "uiPart" }>

export interface ItemMatch {
  harness?: string
  type: string
}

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

/** `item` through the last renderer matching it, which gets `fallback` as `next`; `fallback()` without one. */
export function renderHarnessItem(item: HarnessItem, fallback: () => ReactNode): ReactNode {
  const registered = itemRenderers.findLast((entry) => isMatching(entry.match, item))
  return registered ? registered.render(item, fallback) : fallback()
}

/** Render UI-only parts of `tool` with `render`, in place of an earlier registration of that tool. */
export function registerUiPartRenderer(tool: string, render: UiPartRenderer): void {
  uiPartRenderers.set(tool, render)
}

/** `part` through its tool's renderer, which gets `fallback` as `next`; `fallback()` without one. */
export function renderUiPart(part: UiPartItem, fallback: () => ReactNode): ReactNode {
  const render = uiPartRenderers.get(part.tool)
  return render ? render(part, fallback) : fallback()
}
