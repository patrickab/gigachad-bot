// The shell commands a user runs in a thread with `!` and `!!`; their output appears in the transcript.
import { useCallback } from "react"
import { runThreadShell } from "@/lib/client"

/** Run `command` in the thread's folder. With `context` (`!`) the agent gets the output with the next message. */
export function useThreadShell(threadId: string): (command: string, context: boolean) => Promise<void> {
  return useCallback(async (command: string, context: boolean) => {
    await runThreadShell(threadId, command, context)
  }, [threadId])
}
