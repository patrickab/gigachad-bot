// A tab that names a Pi session instead of a thread: saved before agent threads, or opened for a session that is no thread.
// It hands over to the session's thread, else shows its read-only transcript.
"use client"

import { useEffect, useRef, useState, type ReactNode } from "react"
import type { FileLinks } from "@/components/content/LaTeXMarkdown"
import { ErrorText } from "@/components/ui/ErrorText"
import { threadItem, type WorkspaceItem } from "@/contexts/TabContext"
import { fetchLegacySessionItems, threadOfSession, type Transcript } from "@/lib/client"
import { errorMessage } from "@/lib/utils"
import { ThreadTranscript } from "./ThreadTranscript"

const NO_FILE_LINKS: FileLinks = { base: "", open: () => {} }

type Resolution =
  | { kind: "resolving" }
  | { kind: "opened" }
  | { kind: "readOnly"; transcript: Transcript }
  | { kind: "failed"; message: string }

export function legacySessionItem(sessionId: string, repo: string, projectSlug: string | null): WorkspaceItem {
  return { kind: "pi", path: repo.split("/").pop() || repo, projectSlug, pi: { sessionId, repo } }
}

/** The session's thread tab, else the tab of its read-only transcript. */
export async function piSessionTabItem(sessionId: string, repo: string, projectSlug: string | null): Promise<WorkspaceItem> {
  const thread = await threadOfSession(sessionId)
  return thread ? threadItem(thread, projectSlug) : legacySessionItem(sessionId, repo, projectSlug)
}

async function resolve(sessionId: string): Promise<{ threadId: string } | { transcript: Transcript }> {
  const thread = await threadOfSession(sessionId)
  if (thread) return { threadId: thread.threadId }
  const { items } = await fetchLegacySessionItems(sessionId)
  return { transcript: { items, streaming: null, status: "idle", dialog: null } }
}

/** `onOpened` hears the session's thread id; it is not called for a session without one. */
export function LegacySessionTab({ sessionId, topBar, onOpened }: {
  sessionId: string
  topBar: ReactNode
  onOpened?: (threadId: string) => void
}) {
  const [resolution, setResolution] = useState<Resolution>({ kind: "resolving" })
  const onOpenedRef = useRef(onOpened)
  useEffect(() => { onOpenedRef.current = onOpened }, [onOpened])

  useEffect(() => {
    let isCurrent = true
    resolve(sessionId).then(
      (resolved) => {
        if (!isCurrent) return
        if ("threadId" in resolved) {
          setResolution({ kind: "opened" })
          onOpenedRef.current?.(resolved.threadId)
        } else {
          setResolution({ kind: "readOnly", transcript: resolved.transcript })
        }
      },
      (cause: unknown) => { if (isCurrent) setResolution({ kind: "failed", message: errorMessage(cause, "Could not open this session") }) },
    )
    return () => { isCurrent = false }
  }, [sessionId])

  if (resolution.kind === "readOnly") {
    return (
      <section className="relative flex min-h-0 min-w-0 flex-1 flex-col">
        {topBar}
        <ThreadTranscript transcript={resolution.transcript} fileLinks={NO_FILE_LINKS} />
      </section>
    )
  }
  return (
    <section className="flex min-h-0 min-w-0 flex-1 flex-col items-center justify-center gap-1 px-6 text-center text-sm text-ink-muted">
      {topBar}
      {resolution.kind === "failed" ? <ErrorText>{resolution.message}</ErrorText> : <p>Opening session…</p>}
    </section>
  )
}
