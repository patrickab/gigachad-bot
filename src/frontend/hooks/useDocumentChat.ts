// One file's chat as an agent thread (contract workbench-chat): which thread shows, the lead its first prompt owes, PDF pending state.
// Shared by the desktop workbench chat (`features/workbench`) and the phone's document chat (`features/mobile/workbench`).
// - The item's binding keeps its session names, the ids it holds are thread ids (old Pi session ids are carried over by the backend)
// - The lead's rules (its lines, when it is owed) live in `lib/workbenchLead`, shared with the phone's document chat
// - Whether a thread holds a user message comes from its live thread (imported history included), held while `enabled`,
//   and is kept from its first load: a command sent meanwhile leaves the lead owed. The composers stay disabled until
//   that load, so no prompt goes out before it is known
"use client"

import { useEffect, useEffectEvent, useState, useSyncExternalStore } from "react"
import { usePolling } from "@/hooks/usePolling"
import { ApiError, liveThread, markWorkbenchChatInformed, openWorkbenchChat, type LiveThreadState, type OpenedWorkbenchChat } from "@/lib/client"
import type { ModelRef } from "@/lib/domain/threads"
import { hasFileMoved, holdsUserMessage, isLeadOwed, workbenchLead } from "@/lib/workbenchLead"
import { errorMessage } from "@/lib/utils"

/** Poll interval while the backend extracts a PDF chat's text. */
const PDF_TEXT_POLL_MS = 5000

/** The thread a tab's item shows, for owners that keep it (a workbench or notebook item), and how the item learns another one. */
export interface DocumentChatBinding {
  sessionId: string | undefined
  onSessionChange: (sessionId: string) => void
}

/** Open the chat of `path` on `threadId`. One the user or the engine no longer has falls back to the file's active thread. */
export async function openChatOn(path: string, threadId: string | undefined): Promise<OpenedWorkbenchChat> {
  try {
    return await openWorkbenchChat({ path, threadId })
  } catch (cause) {
    if (threadId !== undefined && cause instanceof ApiError && cause.status === 404) return openWorkbenchChat({ path })
    throw cause
  }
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
  /** Whether the thread the item asks for is another than the open one: it still opens, or could not (`error`). */
  isSwitching: boolean
  /** Try again to open a thread that failed to. */
  retry: () => void
  /** Show thread `threadId` of the file. */
  select: (threadId: string) => void
  /** Start a new thread of the file on `model` (the shown thread's), null for its role's defaults. */
  reset: (model: ModelRef | null) => void
}

const subscribeToNothing = () => () => {}

/** Whether the thread holds a user message, null while it is not loaded. Turns left out count as one: a thread that long was told its file. */
function hasLoadedUserMessage({ isLoaded, thread }: LiveThreadState): boolean | null {
  return isLoaded ? thread.earlier !== null || holdsUserMessage(thread.transcript.items) : null
}

/** Whether the thread of `chat` held a user message when first loaded after `chat` opened, null until then. */
function useHadUserMessage(chat: OpenedWorkbenchChat | null, isHeld: boolean): boolean | null {
  const live = chat && isHeld ? liveThread(chat.thread.threadId) : null
  useEffect(() => live?.attach(), [live])
  const read = () => (live ? hasLoadedUserMessage(live.store.get()) : null)
  const loaded = useSyncExternalStore(live?.store.subscribe ?? subscribeToNothing, read, read)
  const [first, setFirst] = useState<{ chat: OpenedWorkbenchChat; hadUserMessage: boolean } | null>(null)
  if (first && first.chat === chat) return first.hadUserMessage
  // Set while rendering, so the answer is there in the same render that enables the composer
  if (chat && loaded !== null) setFirst({ chat, hadUserMessage: loaded })
  return loaded
}

/**
 * The chat of `path` (`openWorkbenchChat`): the thread `binding` names, else the file's active one, else a new one.
 *
 * - The backend links every thread to `path`, so every device reopens the same thread and lists the same ones
 * - `lead(cwd)`, given the folder the thread runs in (an attached one runs where it began), names the file to a thread without a user message (`File:`, `Project:`, `Canvas:`), and once more to a thread `path` moved to (a renamed file, `markWorkbenchChatInformed`).
 *   A PDF's lead also names its extracted text (`Text: <path>`, G3), a LaTeX chat's the template sets (`Templates: <path>`); while a PDF's text is extracted the chat is `pending` and polls until it is ready
 * - A thread the item names that the user or the engine no longer has (404) falls back to the file's active one
 * - Nothing opens (no thread starts) while `enabled` is false, e.g. while a workbench's chat drawer is closed. A thread already open stays
 */
export function useDocumentChat(path: string, lead: (cwd: string) => string, binding?: DocumentChatBinding, enabled = true): DocumentChat {
  const [opened, setOpened] = useState<{ path: string; chat: OpenedWorkbenchChat } | null>(null)
  const [failure, setFailure] = useState<{ path: string; message: string } | null>(null)
  const [attempt, setAttempt] = useState(0)
  const [localId, setLocalId] = useState<string | undefined>(undefined)
  const [leadSent, setLeadSent] = useState<ReadonlySet<string>>(() => new Set())
  // Closed after it failed: opening it again is a new try, which must not start out as failed
  if (!enabled && failure) setFailure(null)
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
    openChatOn(path, requested)
      .then((chat) => { if (!cancelled) onOpened(chat) }, (cause: unknown) => { if (!cancelled) onFailed(cause) })
    return () => { cancelled = true }
  }, [enabled, path, requested, shownId, attempt])

  const hadUserMessage = useHadUserMessage(current, enabled)
  // Counts as owed while the transcript is unknown: a pending PDF must not be sent anything yet
  const owed = !!current && !!shownId && !leadSent.has(shownId) && isLeadOwed(current, hadUserMessage === true)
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

  const shownLead = owed && current && !pending && hadUserMessage !== null ? workbenchLead(lead(current.thread.cwd), current) : undefined

  const onLeadSent = () => {
    if (!current || !shownId) return
    setLeadSent((sent) => new Set(sent).add(shownId))
    if (!hasFileMoved(current)) return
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
  const retry = () => {
    setFailure(null)
    setAttempt((count) => count + 1)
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
    isSwitching: shownId !== undefined && requested !== undefined && requested !== shownId,
    retry,
    select,
    reset,
  }
}
