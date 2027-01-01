// The preview of a thread's workspace: reading it, keeping it running while the user looks at it, starting and stopping it,
// and replacing its data.
"use client"

import { useCallback, useEffect, useMemo, useState } from "react"
import { useThreadWorkspaceState } from "@/features/threads/threadWorkspace"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { keepThreadPreview, selectThreadPreview, stopThreadPreview, threadWorkspaceResource } from "@/lib/client"
import type { ThreadWorkspace, WorkspacePreview } from "@/lib/domain/threads"

/** Must stay well below the backend's `IDLE_SECONDS`, after which it stops a preview nobody kept. */
export const KEEP_ALIVE_MS = 5 * 60_000

/** The agent page's `sessionStorage`, which the preview's frame takes over once. */
export interface PageCopy {
  session: Record<string, string>
  isTaken: boolean
}

export interface PreviewStart {
  /** Select the preview again, which starts it unless it runs. */
  start: () => void
  /** Also true while the data is being replaced. */
  isStarting: boolean
  /** Restart the preview on a fresh copy of the development data; what was entered in it is lost. */
  replaceData: () => void
  /** The request to replace the data is under way, so the page still there is about to go. */
  isReplacingData: boolean
  /** The last failed start, replacement or stop, "" when none. */
  error: string
  /** The state the page opened last starts with, null for its address alone. */
  pageCopy: PageCopy | null
}

/** A released workspace counts: starting its preview gives the session a worktree again. */
function canHavePreview(workspace: ThreadWorkspace | null | undefined): boolean {
  return !!workspace && workspace.state !== "landed"
}

function useKeepAlive(isKept: boolean, keep: () => void): void {
  useEffect(() => {
    if (!isKept) return
    const keepInView = () => { if (document.visibilityState === "visible") keep() }
    const timer = setInterval(keepInView, KEEP_ALIVE_MS)
    document.addEventListener("visibilitychange", keepInView)
    return () => {
      clearInterval(timer)
      document.removeEventListener("visibilitychange", keepInView)
    }
  }, [isKept, keep])
}

/** The origin of `url`, the same for `localhost` and `127.0.0.1`. */
function originOf(url: string): string {
  const parsed = new URL(url)
  if (parsed.hostname === "localhost") parsed.hostname = "127.0.0.1"
  return parsed.origin
}

/** The address of the preview's page the agent has open at `agentPage`, for the user's browser; null for a page of another site. */
export function previewPageUrl(preview: WorkspacePreview, agentPage: string): string | null {
  if (preview.url === null || !URL.canParse(agentPage)) return null
  if (originOf(agentPage) !== originOf(preview.agent_url)) return null
  const page = new URL(agentPage)
  // Both addresses lead to the same app under the same path, through different gates
  const url = new URL(preview.url)
  url.pathname = page.pathname
  url.search = page.search
  url.hash = page.hash
  return url.href
}

export interface PreviewControl extends PreviewStart {
  /** Close the preview: it stops unless the agent's browser has it open. */
  stop: () => void
  /** The user closed the preview and it has not stopped since: it runs on for the agent, or the stop is under way. */
  isClosed: boolean
  /** Open the preview at `url`, one of its pages, with `session` as its `sessionStorage` when given. */
  openPage: (url: string, session?: Record<string, string>) => void
  /** The page last opened with `openPage`, null for the preview's start page. */
  pageUrl: string | null
  /** How often a page was opened, so that opening the same one again loads it again. */
  pageRound: number
  /** How often the user opened the preview here. */
  openCount: number
}

export function usePreviewControl(threadId: string): PreviewControl {
  const [openCount, setOpenCount] = useState(0)
  const [isClosed, setIsClosed] = useState(false)
  const [pageUrl, setPageUrl] = useState<string | null>(null)
  const [pageCopy, setPageCopy] = useState<PageCopy | null>(null)
  const [pageRound, setPageRound] = useState(0)
  const { state } = useThreadWorkspaceState(threadId)
  // What the user closed or opened belongs to one workspace's preview; after a landing the thread goes on in a fresh one
  const workspaceId = state?.workspace?.id
  const [controlledId, setControlledId] = useState(workspaceId)
  if (workspaceId !== undefined && workspaceId !== controlledId) {
    setControlledId(workspaceId)
    setIsClosed(false)
    setPageUrl(null)
  }
  // Once it stopped, a later start by the agent shows it again
  if (isClosed && state?.preview?.state === "stopped") setIsClosed(false)
  const selectPreview = useCallback(async () => {
    threadWorkspaceResource(threadId).set(await selectThreadPreview(threadId))
  }, [threadId])
  const selectFreshPreview = useCallback(async () => {
    threadWorkspaceResource(threadId).set(await selectThreadPreview(threadId, true))
  }, [threadId])
  const stopPreview = useCallback(async () => {
    try {
      threadWorkspaceResource(threadId).set(await stopThreadPreview(threadId))
    } catch (error) {
      setIsClosed(false)
      throw error
    }
  }, [threadId])
  const { run: runSelection, pending: isSelecting, error: startError, setError: setStartError } = useAsyncAction(selectPreview, "Could not start the preview")
  const { run: runReplacement, pending: isReplacingData, error: replaceError, setError: setReplaceError } = useAsyncAction(selectFreshPreview, "Could not replace the preview's data")
  const { run: runStop, error: stopError, setError: setStopError } = useAsyncAction(stopPreview, "Could not stop the preview")
  const isStarting = isSelecting || isReplacingData
  const clearErrors = useCallback(() => {
    setStartError("")
    setReplaceError("")
    setStopError("")
  }, [setStartError, setReplaceError, setStopError])
  // A preview that stopped by itself opens at its start page again; a page whose start is under way stays
  if (pageUrl !== null && !isStarting && state?.preview?.state === "stopped") setPageUrl(null)
  const start = useCallback(() => {
    clearErrors()
    setIsClosed(false)
    setOpenCount((count) => count + 1)
    void runSelection()
  }, [runSelection, clearErrors])
  const replaceData = useCallback(() => {
    clearErrors()
    void runReplacement()
  }, [runReplacement, clearErrors])
  const openPage = useCallback((url: string, session?: Record<string, string>) => {
    setPageUrl(url)
    setPageCopy(session ? { session, isTaken: false } : null)
    setPageRound((round) => round + 1)
    start()
  }, [start])
  const stop = useCallback(() => {
    clearErrors()
    // Not at the answer, which could come after the user opened the preview again
    setIsClosed(true)
    setPageUrl(null)
    void runStop()
  }, [runStop, clearErrors])
  const error = startError || replaceError || stopError
  // A copy belongs to its page: the start page opens without it
  const shownCopy = pageUrl === null ? null : pageCopy
  return useMemo(
    () => ({ start, stop, isStarting, replaceData, isReplacingData, error, openCount, isClosed, openPage, pageUrl, pageCopy: shownCopy, pageRound }),
    [start, stop, isStarting, replaceData, isReplacingData, error, openCount, isClosed, openPage, pageUrl, shownCopy, pageRound],
  )
}

/** The thread's preview, a running one kept while `isInView`; undefined until the workspace is read (`readError` says why that failed), null when there is none. */
export function useWorkspacePreview(threadId: string, isInView: boolean): { preview: WorkspacePreview | null | undefined; readError: string | null } {
  const { state, error: readError } = useThreadWorkspaceState(threadId)
  const keep = useCallback(() => {
    // A failed keep is no news to the user: the next one comes, and the poll shows a stopped preview.
    keepThreadPreview(threadId).then((answer) => threadWorkspaceResource(threadId).set(answer), () => {})
  }, [threadId])
  const preview = canHavePreview(state?.workspace) ? state?.preview : state ? null : undefined
  useKeepAlive(isInView && (preview?.state === "ready" || preview?.state === "starting"), keep)
  return { preview, readError }
}
