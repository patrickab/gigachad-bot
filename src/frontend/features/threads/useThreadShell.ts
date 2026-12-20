// A thread's `!`/`!!` shell commands (contract pi-tab-threads, "Shell commands"): run in the thread's folder by the backend.
// - The run's output reaches the transcript as the thread's `shell` UI-only part, announced by `ui_parts_changed`; the hook
//   answers nothing of its own
// - `context` (`!`): the backend sends the output with the thread's next message; `!!` only shows it
import { useCallback } from "react"
import { runThreadShell } from "@/lib/backend/api"

/** Run `command` in `threadId`'s folder; rejects with the route's message when the run is refused. */
export function useThreadShell(threadId: string): (command: string, context: boolean) => Promise<void> {
  return useCallback(async (command: string, context: boolean) => {
    await runThreadShell(threadId, command, context)
  }, [threadId])
}
