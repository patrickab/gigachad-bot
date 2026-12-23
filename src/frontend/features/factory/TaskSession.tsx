// A factory agent's session, read-only, drawn by the thread view's transcript (`features/pi/ThreadTranscript`), so there is one
// rendering of ThreadItems. Its transcript comes from `useTaskSession`.
"use client"

import type { FileLinks } from "@/components/content/LaTeXMarkdown"
import { ThreadTranscript, type Transcript } from "@/features/pi/ThreadTranscript"

/** The session is read-only here: its file links open nothing. */
const NO_FILE_LINKS: FileLinks = { base: "", open: () => {} }

/** A factory agent's session as the question and answer cards of a thread. */
export function TaskSession({ transcript }: { transcript: Transcript | null }) {
  if (!transcript) return <div className="flex h-full items-center justify-center text-xs text-ink-faint">Loading session</div>
  return <div className="relative flex h-full w-full flex-col overflow-hidden"><ThreadTranscript transcript={transcript} fileLinks={NO_FILE_LINKS} /></div>
}
