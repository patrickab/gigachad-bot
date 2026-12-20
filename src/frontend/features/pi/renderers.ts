/**
 * UI extension points of the Pi transcript (F2, F2b): native React UI for a tool or a `custom` message type.
 *
 * - Tool renderers live in the registry the chat shares (`features/conversation/tools/renderers.ts`), re-exported here
 * - A message renderer turns a `custom` message of its `customType` into a card, or passes by returning `next()`
 *
 * - Every message renderer also renders the thread view's Pi harness items of type `custom/<customType>` (contract
 *   thread-view-docked): the item's payload (`content`, `details`, `display`) becomes the `CustomMessage` it reads
 *
 * After pi-web.dev's `resolve(toolName, next)` chain.
 */
import type { ReactNode } from "react"
import { registerItemRenderer, type HarnessItem } from "@/features/threads/renderers"
import type { CustomMessage } from "./types"

const PI_HARNESS = "pi"

export { registerToolRenderer, renderToolCall } from "@/features/conversation/tools/renderers"

export type MessageRenderer = (message: CustomMessage, next: () => ReactNode) => ReactNode

const messageRenderers = new Map<string, MessageRenderer>()

/** Render `custom` messages of `customType` with `render`, in place of an earlier registration of that type. */
export function registerMessageRenderer(customType: string, render: MessageRenderer): void {
  messageRenderers.set(customType, render)
  registerItemRenderer({ harness: PI_HARNESS, type: `custom/${customType}` }, (item, next) => render(customMessageOf(item, customType), next))
}

/** The Pi custom message a thread's `custom/<customType>` harness item carries in its payload. */
function customMessageOf(item: HarnessItem, customType: string): CustomMessage {
  const payload = typeof item.payload === "object" && item.payload !== null && !Array.isArray(item.payload) ? item.payload : {}
  const content = (payload.content ?? "") as CustomMessage["content"]
  const timestamp = typeof payload.timestamp === "number" ? payload.timestamp : 0
  return { role: "custom", customType, content, display: payload.display !== false, details: payload.details ?? undefined, timestamp }
}

/** `message` through its `customType`'s renderer, which gets `fallback` (its text) as `next`; `fallback()` without one. */
export function renderCustomMessage(message: CustomMessage, fallback: () => ReactNode): ReactNode {
  const render = messageRenderers.get(message.customType)
  return render ? render(message, fallback) : fallback()
}

/** Plain text of a user or custom message's content. */
export function textOf(content: string | { type: string; text?: string }[]): string {
  if (typeof content === "string") return content
  return content.flatMap((block) => (block.type === "text" && block.text ? [block.text] : [])).join("\n")
}
