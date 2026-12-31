// The threads whose overview stands in place of their chat.
import { createStore } from "@/lib/store"

export const shownOverviews = createStore<Readonly<Record<string, true | undefined>>>({})

export function showOverview(threadId: string): void {
  shownOverviews.set({ ...shownOverviews.get(), [threadId]: true })
}

/** From the overview to the chat below it. Tells whether the overview was shown. */
export function leaveOverview(threadId: string): boolean {
  const { [threadId]: isShown = false, ...others } = shownOverviews.get()
  if (isShown) shownOverviews.set(others)
  return isShown
}
