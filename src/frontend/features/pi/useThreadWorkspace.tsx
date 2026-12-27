// A thread's workspace in the Pi tab (contract thread-workspaces): its controls in the composer row and its `Diff` pinned tab.
// - `controls` (./ThreadWorkspaceControls) go into the composer's leading row after the repo label, `panel` into `ThreadView`'s
//   `aside`; both read the thread's shared workspace state and show nothing without a workspace
// - Diff opens the `Diff` tab and reads the workspace's diff again (`readThreadWorkspaceDiff`: its worktree, uncommitted changes
//   included, against where its branch left the target or, chosen, the commit it started on); closing the tab, shutting the sidebar on its
//   changed files or the workspace ending drops it
// - The key `d` toggles: with the diff in front it closes it and puts the file panel back as it was before
// - Review comments on the diff go to the thread as one message: steering a running turn, else as a new prompt
"use client"

import { GitCompare, RefreshCw } from "lucide-react"
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react"
import { ErrorText } from "@/components/ui/ErrorText"
import { IconButton } from "@/components/ui/IconButton"
import { PinnedPanel, useFreePanelFront, usePanelTabShown, useRememberPanelView } from "@/features/editor/FilePanel"
import { LazyBranchDiff } from "@/features/editor/diff/LazyDiffViewer"
import { useBranchDiff, useBranchReview } from "@/features/editor/diff/useBranchDiff"
import { useThreadSelector } from "@/features/threads/useThread"
import { useThreadWorkspaceState } from "@/features/threads/threadWorkspace"
import { readThreadWorkspaceDiff, sendToThread, type LiveThreadState } from "@/lib/client"
import { cancelInteraction, startInteraction } from "@/lib/perf"
import type { DiffStart } from "@/lib/domain/files"
import { ThreadWorkspaceControls } from "./ThreadWorkspaceControls"

/** The file panel's pinned tab after the preview (3). */
const DIFF_TAB_ORDER = 4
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

function WorkspaceDiffTab({ threadId, revision, onRefresh, onClose }: { threadId: string; revision: number; onRefresh: () => void; onClose: () => void }) {
  const { state } = useThreadWorkspaceState(threadId)
  const send = useSendToThread(threadId)
  const [start, setStart] = useState<DiffStart>("target")
  const hasStart = Boolean(state?.workspace?.start_commit)
  const since = hasStart ? start : "target"
  const readDiff = useCallback(() => readThreadWorkspaceDiff(threadId, since), [threadId, since])
  const { files, error } = useBranchDiff(readDiff, revision, true)
  const review = useBranchReview(`workspace-diff:${threadId}`, files, { canSend: true, send })
  const isShown = usePanelTabShown(DIFF_TAB_ID)
  useEffect(() => {
    if (error) cancelInteraction("open_diff")
  }, [error])
  const workspace = state?.workspace
  if (!workspace || workspace.state === "landed" || workspace.state === "released") return null
  return (
    <PinnedPanel id={DIFF_TAB_ID} label="Diff" icon={GitCompare} order={DIFF_TAB_ORDER} onClose={onClose} revealKey={String(revision)}>
      <div className="flex min-h-0 flex-1 flex-col">
        <div className="flex shrink-0 items-center gap-2 px-3 py-1.5 text-xs text-ink-muted">
          <span className="min-w-0 truncate">{workspace.branch} → {workspace.target}</span>
          <span className="ml-auto" />
          {review.notes.length > 0 && <button
            type="button"
            disabled={review.sending}
            onClick={() => void review.send()}
            className="rounded-full border border-divider px-2.5 py-1 text-ink transition-colors hover:bg-hover disabled:opacity-40"
          >Send review <span className="tabular-nums opacity-70">{review.notes.length}</span></button>}
          <IconButton icon={RefreshCw} label="Reload the diff" onClick={onRefresh} />
        </div>
        <ErrorText className="px-3 py-1">{error || review.sendError}</ErrorText>
        <div className="min-h-0 flex-1">
          <LazyBranchDiff files={files} start={hasStart ? { value: start, onChange: setStart } : undefined} root={workspace.branch} review={review} onClose={onClose} isShown={isShown} />
        </div>
      </div>
    </PinnedPanel>
  )
}

export function useThreadWorkspace(threadId: string): ThreadWorkspace {
  // The Diff tab's read count, null while the tab is closed; each Diff click reads again and shows the tab
  const [diffRevision, setDiffRevision] = useState<number | null>(null)
  const freePanelFront = useFreePanelFront()
  const rememberPanelView = useRememberPanelView()
  const restorePanelView = useRef<(() => void) | null>(null)
  const showDiff = useCallback(() => {
    freePanelFront()
    setDiffRevision((revision) => (revision ?? 0) + 1)
  }, [freePanelFront])
  const isDiffShown = usePanelTabShown(DIFF_TAB_ID)
  const openDiff = useCallback(() => {
    if (!isDiffShown) {
      startInteraction("open_diff")
      restorePanelView.current = rememberPanelView()
    }
    showDiff()
  }, [isDiffShown, showDiff, rememberPanelView])
  const closeDiff = useCallback(() => {
    cancelInteraction("open_diff")
    setDiffRevision(null)
  }, [])
  const toggleDiff = useCallback(() => {
    if (!isDiffShown) return openDiff()
    closeDiff()
    restorePanelView.current?.()
  }, [isDiffShown, openDiff, closeDiff])
  const controls = useMemo(() => <ThreadWorkspaceControls threadId={threadId} onDiff={openDiff} onToggleDiff={toggleDiff} />, [threadId, openDiff, toggleDiff])
  const panel = diffRevision === null ? null
    : <WorkspaceDiffTab threadId={threadId} revision={diffRevision} onRefresh={showDiff} onClose={closeDiff} />
  return { controls, panel }
}
