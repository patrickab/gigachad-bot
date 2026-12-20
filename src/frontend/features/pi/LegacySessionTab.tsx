// A Pi tab that still names a Pi session instead of a thread: a tab persisted before agent threads (`PiView.sessionId`), or a
// factory board's "Open … session" for a session that is no thread. The one place that reads a Pi session id.
// - Resolves the session to its thread (`threadOfSession`: listed, or the interactive file imported now) and reports it once
//   through `onOpened`, which rewrites the tab to the thread (contract thread-tab-parts)
// - A factory agent's session has no interactive file: it stays a read-only transcript (contract legacy-session-transcript)
//   and never calls `onOpened`
"use client"

import { useEffect, useRef, useState, type ReactNode } from "react"
import type { FileLinks } from "@/components/content/LaTeXMarkdown"
import { ErrorText } from "@/components/ui/ErrorText"
import { threadItem, type WorkspaceItem } from "@/contexts/TabContext"
import { threadOfSession } from "@/features/threads/threadSessions"
import type { Transcript } from "@/features/threads/types"
import { fetchLegacySessionItems } from "@/lib/backend/api"
import { errorMessage } from "@/lib/utils"
import { ThreadTranscript } from "./ThreadTranscript"

/** The read-only transcript opens no files. */
const NO_FILE_LINKS: FileLinks = { base: "", open: () => {} }

type Resolution =
  | { kind: "resolving" }
  | { kind: "opened" }
  | { kind: "readOnly"; transcript: Transcript }
  | { kind: "failed"; message: string }

/** The Pi tab item naming session `sessionId` of folder `repo`, shown by `LegacySessionTab`. */
export function legacySessionItem(sessionId: string, repo: string, projectSlug: string | null): WorkspaceItem {
  return { kind: "pi", path: repo.split("/").pop() || repo, projectSlug, pi: { sessionId, repo } }
}

/** The tab item opening Pi session `sessionId` of folder `repo`: its thread's, else the read-only transcript (`LegacySessionTab`). */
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

/** The tab's top bar (`topBar`, without a thread) over the session's resolution: opening, its read-only transcript or the error. */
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
      <section className="flex min-h-0 min-w-0 flex-1 flex-col">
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
