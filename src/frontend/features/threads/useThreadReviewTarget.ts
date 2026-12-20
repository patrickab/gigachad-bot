// A diff review's delivery to an agent thread: the candidates are the user's threads working in the diff's folder or
// below it, newest first and preselected; sending posts the review straight to the chosen thread as one message,
// steering a running turn, else as a new prompt.
// - Shaped like the editor diff's `ReviewTarget` without importing it: features/threads may not import features/editor,
//   so the caller hands this to the diff viewer
// - No candidate -> undefined, the viewer keeps its clipboard copy
import { useMemo, useState } from "react"
import { sendToThread } from "@/lib/backend/api"
import { useThreads } from "./threadLists"
import type { ThreadId, ThreadSummary } from "./types"

export interface ReviewTargetOption {
  id: ThreadId
  label: string
}

/** A review target with a choice among threads; `send` posts the text to the chosen one. */
export interface ThreadReviewTarget {
  send: (text: string) => Promise<void>
  canSend: boolean
  choice: { options: ReviewTargetOption[]; chosen: ThreadId; choose: (threadId: ThreadId) => void }
}

function withoutTrailingSlash(path: string): string {
  return path.length > 1 ? path.replace(/\/+$/, "") : path
}

/** `cwd` is `folder` itself or a path inside it, never a sibling sharing its name as a prefix. */
export function isWithinFolder(cwd: string, folder: string): boolean {
  const normalizedFolder = withoutTrailingSlash(folder)
  const normalizedCwd = withoutTrailingSlash(cwd)
  return normalizedCwd === normalizedFolder || normalizedCwd.startsWith(folderPrefix(folder))
}

function newestFirst(a: ThreadSummary, b: ThreadSummary): number {
  return Date.parse(b.createdAt) - Date.parse(a.createdAt)
}

function folderPrefix(folder: string): string {
  const normalizedFolder = withoutTrailingSlash(folder)
  return normalizedFolder === "/" ? "/" : `${normalizedFolder}/`
}

function optionLabel(thread: ThreadSummary, folder: string): string {
  const title = thread.title ?? "Untitled thread"
  const subfolder = withoutTrailingSlash(thread.cwd).slice(folderPrefix(folder).length)
  return subfolder ? `${title} · ${subfolder}` : title
}

/** The review target for the diff of `folder`, undefined while no thread of the user works there. */
export function useThreadReviewTarget(folder: string): ThreadReviewTarget | undefined {
  const { threads } = useThreads()
  const candidates = useMemo(
    () => threads.filter((thread) => isWithinFolder(thread.cwd, folder)).sort(newestFirst),
    [threads, folder],
  )
  const [pickedThreadId, setPickedThreadId] = useState<ThreadId | null>(null)

  const chosen = candidates.find((thread) => thread.threadId === pickedThreadId) ?? candidates[0]
  if (!chosen) return undefined
  return {
    canSend: true,
    send: (text) => sendToThread(chosen.threadId, text, [], chosen.status === "running" ? "steer" : "prompt"),
    choice: {
      options: candidates.map((thread) => ({ id: thread.threadId, label: optionLabel(thread, folder) })),
      chosen: chosen.threadId,
      choose: setPickedThreadId,
    },
  }
}
