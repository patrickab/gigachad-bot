// A thread's workspace in the agent tab: its controls for the composer row and the `Diff` tab of the file panel, where a review of the changes goes to the agent.
"use client"

import { GitCompare } from "lucide-react"
import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react"
import { ErrorText } from "@/components/ui/ErrorText"
import { PinnedPanel, usePanelTabShown, usePanelView } from "@/features/editor/FilePanel"
import { LazyBranchDiff } from "@/features/editor/diff/LazyDiffViewer"
import { useReviewNotes } from "@/features/editor/diff/review"
import { useBranchReview, useLiveBranchDiff } from "@/features/editor/diff/useBranchDiff"
import { useThreadSelector } from "@/features/threads/useThread"
import { useThreadWorkspaceState } from "@/features/threads/threadWorkspace"
import { readThreadWorkspaceDiff, sendToThread, type LiveThreadState } from "@/lib/client"
import { cancelInteraction, startInteraction } from "@/lib/perf"
import type { DiffStart } from "@/lib/domain/files"
import { ThreadWorkspaceControls } from "./ThreadWorkspaceControls"

const DIFF_TAB_ID = "workspace-diff"

export interface ThreadWorkspace {
  /** The branch icon with the workspace's popover for the composer row. */
  controls: ReactNode
  /** The `Diff` pinned tab while open. */
  panel: ReactNode
}

const selectIsRunning = (state: LiveThreadState) => state.summary?.status === "running"

/** Send `text` to the thread's agent: steering its running turn, else as a new prompt. */
function useSendToThread(threadId: string): (text: string) => Promise<void> {
  const isRunning = useThreadSelector(threadId, selectIsRunning)
  return useCallback((text: string) => sendToThread(threadId, text, [], isRunning ? "steer" : "prompt"), [threadId, isRunning])
}

function WorkspaceDiffTab({ threadId, openedCount, onClose }: { threadId: string; openedCount: number; onClose: () => void }) {
  const { state } = useThreadWorkspaceState(threadId)
  const send = useSendToThread(threadId)
  const [start, setStart] = useState<DiffStart>("target")
  const hasStart = Boolean(state?.workspace?.start_commit)
  const since = hasStart ? start : "target"
  const readDiff = useCallback(() => readThreadWorkspaceDiff(threadId, since), [threadId, since])
  const isShown = usePanelTabShown(DIFF_TAB_ID)
  const { files, error } = useLiveBranchDiff(readDiff, state?.workspace?.path ?? null, isShown)
  const review = useBranchReview(useReviewNotes(`workspace-diff:${threadId}`), files, { canSend: true, send })
  useEffect(() => {
    if (error) cancelInteraction("open_diff")
  }, [error])
  const workspace = state?.workspace
  if (!workspace || workspace.state === "landed" || workspace.state === "released") return null
  return (
    <PinnedPanel id={DIFF_TAB_ID} label="Diff" icon={GitCompare} place="result" isCentered onClose={onClose} revealKey={String(openedCount)}>
      <div className="flex min-h-0 flex-1 flex-col">
        <ErrorText className="px-3 py-1">{error || review.sendError}</ErrorText>
        <div className="min-h-0 flex-1">
          <LazyBranchDiff
            files={files} root={workspace.branch} review={review} onClose={onClose} isShown={isShown}
            start={hasStart ? { value: start, onChange: setStart } : undefined}
            heading={`${workspace.branch} → ${workspace.target}`}
            headerAction={review.notes.length > 0 && <button
              type="button"
              disabled={review.sending}
              onClick={() => void review.send()}
              className="shrink-0 rounded-full border border-divider px-2.5 py-0.5 text-xs text-ink transition-colors hover:bg-hover disabled:opacity-40"
            >Send review <span className="tabular-nums opacity-70">{review.notes.length}</span></button>}
          />
        </div>
      </div>
    </PinnedPanel>
  )
}

export function useThreadWorkspace(threadId: string): ThreadWorkspace {
  // Null while the tab is closed; each new number brings it to the front
  const [openedCount, setOpenedCount] = useState<number | null>(null)
  const openDiff = useCallback(() => setOpenedCount((count) => (count ?? 0) + 1), [])
  const dropDiff = useCallback(() => {
    cancelInteraction("open_diff")
    setOpenedCount(null)
  }, [])
  const { isShown, close, toggle } = usePanelView(DIFF_TAB_ID, openDiff, dropDiff)
  const controls = useMemo(() => {
    const timed = (show: () => void) => () => {
      if (!isShown) startInteraction("open_diff")
      show()
    }
    return <ThreadWorkspaceControls threadId={threadId} onToggleDiff={timed(toggle)} />
  }, [threadId, isShown, toggle])
  const panel = openedCount === null ? null
    : <WorkspaceDiffTab threadId={threadId} openedCount={openedCount} onClose={close} />
  return { controls, panel }
}
