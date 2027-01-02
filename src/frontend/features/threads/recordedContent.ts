// What the performance records count of a thread: its messages, the user's newest one and whether the model answered it.
// Every view that records a thread uses these selectors, so that the records of desktop and phone compare.
import type { LiveThreadState, ThreadItem } from "@/lib/client"

export const selectMessageCount = ({ thread: { transcript } }: LiveThreadState): number =>
  transcript.items.filter(({ kind }) => kind === "user" || kind === "assistant").length

/** The newest message of the user that the agent has read. */
export const selectQuestion = ({ thread: { transcript } }: LiveThreadState): string | null =>
  transcript.items.findLast(({ kind }) => kind === "user")?.itemId ?? null

/** The user's newest message, also one the agent has not read yet. */
export const selectOwnMessage = (state: LiveThreadState): string | null => state.thread.pending.at(-1)?.id ?? selectQuestion(state)

function isModelOutput(item: ThreadItem): boolean {
  if (item.kind === "assistant" || item.kind === "reasoning") return item.text.trim() !== ""
  return item.kind === "toolCall"
}

/** Whether the model answered anything after the newest question. */
export function selectHasOutput({ thread: { transcript: { items, streaming } } }: LiveThreadState): boolean {
  if (streaming && isModelOutput(streaming)) return true
  const latest = items.findLast((item) => item.kind === "user" || isModelOutput(item))
  return latest !== undefined && latest.kind !== "user"
}
