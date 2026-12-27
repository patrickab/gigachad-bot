// A factory agent's session, read-only, drawn by the thread view's transcript (`features/pi/ThreadTranscript`), so there is one
// rendering of ThreadItems. What it shows comes from `useTaskSession`; the phone draws the same read in `mobile/factory/TaskScreen`.
// - Shows the read's error itself, in the transcript's place or above a held one: a caller that shows it too shows it twice
"use client"

import type { FileLinks } from "@/components/content/LaTeXMarkdown"
import { ErrorText } from "@/components/ui/ErrorText"
import { ThreadTranscript } from "@/features/pi/ThreadTranscript"
import { sessionPlaceholder, type TaskSessionRead } from "./useTaskSession"

/** The session is read-only here: its file links open nothing. */
const NO_FILE_LINKS: FileLinks = { base: "", open: () => {} }

/** A factory agent's session as the question and answer cards of a thread, or why there are none. */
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
