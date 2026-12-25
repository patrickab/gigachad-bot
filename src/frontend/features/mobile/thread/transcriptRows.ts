// Turns a transcript's items into the phone's rows: runs of tool calls and thoughts become one row of steps.
// - Items the phone shows nothing for neither make a row nor split a run
import type { ThreadItem } from "@/lib/client"
import { piCustomText } from "@/lib/domain/threads"
import { isRecord } from "@/lib/utils"

export type StepItem = Extract<ThreadItem, { kind: "toolCall" | "reasoning" }>
type HarnessItem = Extract<ThreadItem, { kind: "harness" }>

export type TranscriptRow =
  | { kind: "item"; key: string; item: ThreadItem }
  | { kind: "steps"; key: string; steps: StepItem[] }

/** The text of a displayed Pi `custom/*` message, "" for every other harness record. */
export function harnessText({ type, payload }: HarnessItem): string {
  return type.startsWith("custom/") && isRecord(payload) && payload.display !== false ? piCustomText(payload.content) : ""
}

/** Whether the phone shows nothing for `item`: a hidden harness record, or a reply that only called tools. */
function isBlank(item: ThreadItem): boolean {
  if (item.kind === "harness") return !harnessText(item)
  return item.kind === "assistant" && !item.text.trim()
}

export function transcriptRows(items: readonly ThreadItem[]): TranscriptRow[] {
  const rows: TranscriptRow[] = []
  for (const item of items) {
    if (isBlank(item)) continue
    if (item.kind !== "toolCall" && item.kind !== "reasoning") {
      rows.push({ kind: "item", key: item.itemId, item })
      continue
    }
    const last = rows.at(-1)
    if (last?.kind === "steps") last.steps.push(item)
    else rows.push({ kind: "steps", key: item.itemId, steps: [item] })
  }
  return rows
}
