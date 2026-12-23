// Renders a Pi custom message the way the transcript does: as the thread's `custom/<customType>` harness item, through the
// thread item renderers the Pi message renderers register in (`features/threads/renderers.ts`).
import type { ReactNode } from "react"
import { renderHarnessItem } from "@/features/threads/renderers"
import type { Json } from "@/lib/client"
import type { CustomMessage } from "../types"

/** `message` through its `customType`'s renderer as a Pi harness item, which gets `fallback` as `next`. */
export function renderCustomMessageItem(message: CustomMessage, fallback: () => ReactNode): ReactNode {
  const { customType, content, display, details, timestamp } = message
  const payload = { content, display, details, timestamp } as Json
  return renderHarnessItem({ kind: "harness", itemId: "i1", harness: "pi", type: `custom/${customType}`, payload }, fallback)
}
