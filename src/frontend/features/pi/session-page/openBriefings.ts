// The threads whose briefing is unfolded above the composer.
import { createStore } from "@/lib/store"

export const openBriefings = createStore<ReadonlySet<string>>(new Set())

export function setBriefingOpen(threadId: string, isOpen: boolean): void {
  if (openBriefings.get().has(threadId) === isOpen) return
  const others = [...openBriefings.get()].filter((id) => id !== threadId)
  openBriefings.set(new Set(isOpen ? [...others, threadId] : others))
}
