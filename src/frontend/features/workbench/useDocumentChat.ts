// One file's chat as an agent thread (contract workbench-chat): which thread shows, the lead its first prompt owes, PDF pending state.
// - The item's binding keeps its session names, the ids it holds are thread ids (old Pi session ids are carried over by the backend)
// - Whether a lead is owed comes from the opened thread (no user message yet) or the link's `moved`, never from a message count
"use client"

import { useEffect, useEffectEvent, useState } from "react"
import { usePolling } from "@/hooks/usePolling"
import { ApiError, markWorkbenchChatInformed, openWorkbenchChat, type OpenedWorkbenchChat } from "@/lib/backend/api"
import type { ModelRef } from "@/lib/domain/threads"
import { relativeIn } from "@/lib/paths"
import { errorMessage } from "@/lib/utils"

/** Poll interval while the backend extracts a PDF chat's text. */
const PDF_TEXT_POLL_MS = 5000

/** The thread a tab's item shows, for owners that keep it (a workbench or notebook item), and how the item learns another one. */
export interface DocumentChatBinding {
  sessionId: string | undefined
  onSessionChange: (sessionId: string) => void
}

/** What `DocumentChat` and the chat's owner share about one file's chat thread. */
export interface DocumentChat {
  /** The chat's link key: an absolute file, a LaTeX project folder or a canvas key. */
  path: string
  /** The open thread, null while it opens. */
  opened: OpenedWorkbenchChat | null
  error: string | null
  /** The lines the next prompt starts with, undefined when the thread already knows the file. */
  lead: string | undefined
  /** A PDF whose text is still extracted while the thread still has to be told where it is: nothing may be sent yet. */
  pending: boolean
  onLeadSent: () => void
  /** Show thread `threadId` of the file. */
  select: (threadId: string) => void
  /** Start a new thread of the file on `model` (the shown thread's), null for its role's defaults. */
  reset: (model: ModelRef | null) => void
}

/** The lead of `chat`: the lines naming the file, then a ready PDF text's `Text:` line, then the LaTeX template sets' `Templates:` line. */
function leadOf(named: string, chat: OpenedWorkbenchChat): string {
  const lines = [named]
  if (chat.pdfText?.state === "ready") lines.push(`Text: ${relativeIn(chat.cwd, chat.pdfText.path)}`)
  if (chat.templates) lines.push(`Templates: ${chat.templates}`)
  return lines.join("\n")
}

/**
 * The chat of `path` (`openWorkbenchChat`): the thread `binding` names, else the file's active one, else a new one.
 *
 * - The backend links every thread to `path`, so every device reopens the same thread and lists the same ones
 * - `lead(cwd)` names the file to a thread without a user message (`File:`, `Project:`, `Canvas:`), and once more to a thread `path` moved to (a renamed file, `markWorkbenchChatInformed`).
 *   A PDF's lead also names its extracted text (`Text: <path>`, G3), a LaTeX chat's the template sets (`Templates: <path>`); while a PDF's text is extracted the chat is `pending` and polls until it is ready
 * - A thread the item names that the user or the engine no longer has (404) falls back to the file's active one
 * - Nothing opens (no thread starts) while `enabled` is false, e.g. while a workbench's chat drawer is closed. A thread already open stays
 */
export function useDocumentChat(path: string, lead: (cwd: string) => string, binding?: DocumentChatBinding, enabled = true): DocumentChat {
  const [opened, setOpened] = useState<{ path: string; chat: OpenedWorkbenchChat } | null>(null)
  const [failure, setFailure] = useState<{ path: string; message: string } | null>(null)
  const [localId, setLocalId] = useState<string | undefined>(undefined)
  const [leadSent, setLeadSent] = useState<ReadonlySet<string>>(() => new Set())
  const requested = binding ? binding.sessionId : localId
  const current = opened?.path === path ? opened.chat : null
  const shownId = current?.thread.threadId

  const show = (chat: OpenedWorkbenchChat) => {
    setOpened({ path, chat })
    setFailure(null)
    const threadId = chat.thread.threadId
    if (binding) {
      if (threadId !== binding.sessionId) binding.onSessionChange(threadId)
    } else setLocalId(threadId)
  }
  const fail = (cause: unknown) => setFailure({ path, message: errorMessage(cause, "Could not open the chat of this file") })
  const onOpened = useEffectEvent(show)
  const onFailed = useEffectEvent(fail)

  useEffect(() => {
    if (!enabled || (shownId && (requested === undefined || requested === shownId))) return
    let cancelled = false
    openWorkbenchChat({ path, threadId: requested })
      // A thread the item names that the user or the engine lost falls back to the file's active one
      .catch((cause: unknown) => (requested !== undefined && cause instanceof ApiError && cause.status === 404 ? openWorkbenchChat({ path }) : Promise.reject(cause)))
      .then((chat) => { if (!cancelled) onOpened(chat) }, (cause: unknown) => { if (!cancelled) onFailed(cause) })
    return () => { cancelled = true }
  }, [enabled, path, requested, shownId])

  const owed = !!current && !!shownId && !leadSent.has(shownId) && (!current.hasUserMessage || current.link.moved.includes(shownId))
  const pdfText = current?.pdfText ?? null
  const pending = owed && pdfText?.state === "pending"

  usePolling(async (signal) => {
    try {
      const chat = await openWorkbenchChat({ path, threadId: shownId })
      if (!signal.aborted) setOpened({ path, chat })
    } catch (cause) {
      if (!signal.aborted) fail(cause)
    }
  }, { intervalMs: PDF_TEXT_POLL_MS, active: enabled && pending, runWhileHidden: true })

  const shownLead = owed && current && !pending ? leadOf(lead(current.cwd), current) : undefined

  const onLeadSent = () => {
    if (!current || !shownId) return
    setLeadSent((sent) => new Set(sent).add(shownId))
    if (!current.link.moved.includes(shownId)) return
    markWorkbenchChatInformed(path, shownId).then(
      (link) => setOpened((held) => (held?.path === path && held.chat.thread.threadId === shownId ? { path, chat: { ...held.chat, link } } : held)),
      (cause: unknown) => setFailure({ path, message: errorMessage(cause, "Could not update the chat of this file") }),
    )
  }

  const select = (threadId: string) => {
    if (threadId === shownId) return
    if (binding) binding.onSessionChange(threadId)
    else setLocalId(threadId)
  }
  const reset = (model: ModelRef | null) => {
    openWorkbenchChat({ path, new: true, model }).then(show, fail)
  }

  return {
    path,
    opened: current,
    error: failure?.path === path ? failure.message : null,
    lead: shownLead,
    pending,
    onLeadSent,
    select,
    reset,
  }
}
