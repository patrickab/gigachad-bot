// Renders a Pi custom message as a transcript does, through its registered renderer.
import type { ReactNode } from "react"
import { renderHarnessItem } from "@/features/threads/renderers"
import type { Json } from "@/lib/client"
import type { CustomMessage } from "../types"

/** `fallback` draws a message no renderer takes. */
export function renderCustomMessageItem(message: CustomMessage, fallback: () => ReactNode): ReactNode {
  const { customType, content, display, details, timestamp } = message
  const payload = { content, display, details, timestamp } as Json
  return renderHarnessItem({ kind: "harness", itemId: "i1", harness: "pi", type: `custom/${customType}`, payload }, fallback)
}
