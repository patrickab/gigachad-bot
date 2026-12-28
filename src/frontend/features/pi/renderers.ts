// Registers how a transcript draws Pi's custom messages; tool rows register through the registry shared with the chat.
import type { ReactNode } from "react"
import { registerItemRenderer, type HarnessItem } from "@/features/threads/renderers"
import type { CustomMessage } from "./types"

const PI_HARNESS = "pi"

export { registerToolRenderer, renderToolCall } from "@/features/conversation/tools/renderers"

/** Draws a message, or passes it on by returning `next()`. */
export type MessageRenderer = (message: CustomMessage, next: () => ReactNode) => ReactNode

/** Replaces an earlier registration of `customType`. */
export function registerMessageRenderer(customType: string, render: MessageRenderer): void {
  registerItemRenderer({ harness: PI_HARNESS, type: `custom/${customType}` }, (item, next) => render(customMessageOf(item, customType), next))
}

function customMessageOf(item: HarnessItem, customType: string): CustomMessage {
  const payload = typeof item.payload === "object" && item.payload !== null && !Array.isArray(item.payload) ? item.payload : {}
  const content = (payload.content ?? "") as CustomMessage["content"]
  const timestamp = typeof payload.timestamp === "number" ? payload.timestamp : 0
  return { role: "custom", customType, content, display: payload.display !== false, details: payload.details ?? undefined, timestamp }
}

export function textOf(content: string | { type: string; text?: string }[]): string {
  if (typeof content === "string") return content
  return content.flatMap((block) => (block.type === "text" && block.text ? [block.text] : [])).join("\n")
}
