// A factory agent's session, read-only, drawn like a thread's conversation.
"use client"

import type { FileLinks } from "@/components/content/LaTeXMarkdown"
import { ErrorText } from "@/components/ui/ErrorText"
import { ThreadTranscript } from "@/features/pi/ThreadTranscript"
import { sessionPlaceholder, type TaskSessionRead } from "./useTaskSession"

/** File links open nothing here. */
const NO_FILE_LINKS: FileLinks = { base: "", open: () => {} }

/** The session's transcript, or why there is none, and the error of a failed read. */
export function TaskSession({ session }: { session: TaskSessionRead }) {
  const { transcript, error } = session
  const placeholder = sessionPlaceholder(session)
  return (
    <div className="flex h-full w-full flex-col">
      {transcript && <ErrorText className="px-6 py-2">{error}</ErrorText>}
      <div className="relative flex min-h-0 flex-1 flex-col overflow-hidden">
        {transcript && placeholder === null
          ? <ThreadTranscript transcript={transcript} fileLinks={NO_FILE_LINKS} />
          : <p role="status" className="m-auto max-w-prose px-6 text-center text-xs text-ink-faint">{placeholder}</p>}
      </div>
    </div>
  )
}
