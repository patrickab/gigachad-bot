// A thread's workspace in the Pi tab (contract thread-workspaces): its controls in the composer row and its `Diff` pinned tab.
// - `controls` (./ThreadWorkspaceControls) go into the composer's leading row after the repo label, `panel` into `ThreadView`'s
//   `aside`; both read the thread's shared workspace state and show nothing without a workspace
// - Diff opens the `Diff` tab and reads the workspace's diff again (`readThreadWorkspaceDiff`: its worktree, uncommitted changes
//   included, against where its branch left the target); closing the tab or the workspace ending drops it
// - Review comments on the diff and the controls' `Fix findings` go to the thread as one message: steering a running turn, else as
//   a new prompt
"use client"

import { GitCompare, RefreshCw } from "lucide-react"
import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react"
import { ErrorText } from "@/components/ui/ErrorText"
import { IconButton } from "@/components/ui/IconButton"
import { PinnedPanel } from "@/features/editor/FilePanel"
import { BranchDiff } from "@/features/editor/diff/BranchDiff"
import { formatBranchReview, parseBranchDiff, type BranchDiffFile } from "@/features/editor/diff/branchPatch"
import type { FilePatch } from "@/features/editor/diff/useRootDiff"
import { useReviewSession, type ReviewTarget } from "@/features/editor/diff/useReviewSession"
import { useThreadSelector } from "@/features/threads/useThread"
import { useThreadWorkspaceState } from "@/features/threads/threadWorkspace"
import { readThreadWorkspaceDiff, sendToThread, type LiveThreadState } from "@/lib/client"
import { errorMessage } from "@/lib/utils"
import { ThreadWorkspaceControls } from "./ThreadWorkspaceControls"

/** The file panel's pinned tab after the preview (3). */
const DIFF_TAB_ORDER = 4

export interface ThreadWorkspace {
  /** The branch icon with the workspace's popover for the composer row. */
  controls: ReactNode
  /** The `Diff` pinned tab while open. */
  panel: ReactNode
}

const selectIsRunning = (state: LiveThreadState) => state.summary?.status === "running"

/** The workspace diff's files, read on mount and again on each `revision`; shown files stay until the new ones arrive. */
function useWorkspaceDiff(threadId: string, revision: number): { files: BranchDiffFile[] | undefined; error: string } {
  const [files, setFiles] = useState<BranchDiffFile[]>()
  const [error, setError] = useState("")
  useEffect(() => {
    let cancelled = false
    readThreadWorkspaceDiff(threadId).then(
      (answer) => {
        if (cancelled) return
        setFiles((shown) => parseBranchDiff(answer, shown))
        setError("")
      },
      (cause: unknown) => {
        if (cancelled) return
        setFiles((shown) => shown ?? [])
        setError(errorMessage(cause, "Could not load the changes"))
      },
    )
    return () => { cancelled = true }
  }, [threadId, revision])
  return { files, error }
}

const NO_FILES: BranchDiffFile[] = []

/** Send `text` to the thread's agent: steering its running turn, else as a new prompt. */
export function useSendToThread(threadId: string): (text: string) => Promise<void> {
  const isRunning = useThreadSelector(threadId, selectIsRunning)
  return useCallback((text: string) => sendToThread(threadId, text, [], isRunning ? "steer" : "prompt"), [threadId, isRunning])
}

function WorkspaceDiffTab({ threadId, revision, onRefresh, onClose }: { threadId: string; revision: number; onRefresh: () => void; onClose: () => void }) {
  const { state } = useThreadWorkspaceState(threadId)
  const send = useSendToThread(threadId)
  const { files, error } = useWorkspaceDiff(threadId, revision)
  const shownFiles = files ?? NO_FILES
  const patches = useMemo<Record<string, FilePatch>>(() => Object.fromEntries(shownFiles.map((file) => [file.path, file.patch])), [shownFiles])
  const target: ReviewTarget = {
    canSend: true,
    format: formatBranchReview,
    send,
  }
  const review = useReviewSession(`workspace-diff:${threadId}`, target, shownFiles, patches)
  const workspace = state?.workspace
  if (!workspace || workspace.state === "landed" || workspace.state === "released") return null
  return (
    <PinnedPanel id="workspace-diff" label="Diff" icon={GitCompare} order={DIFF_TAB_ORDER} onClose={onClose} revealKey={String(revision)}>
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
          <BranchDiff files={files} root={workspace.branch} review={{ ...review, patches }} />
        </div>
      </div>
    </PinnedPanel>
  )
}

export function useThreadWorkspace(threadId: string): ThreadWorkspace {
  // The Diff tab's read count, null while the tab is closed; each Diff click reads again and shows the tab
  const [diffRevision, setDiffRevision] = useState<number | null>(null)
  const showDiff = useCallback(() => setDiffRevision((revision) => (revision ?? 0) + 1), [])
  const closeDiff = useCallback(() => setDiffRevision(null), [])
  const send = useSendToThread(threadId)
  const controls = useMemo(() => <ThreadWorkspaceControls threadId={threadId} onDiff={showDiff} onSend={send} />, [threadId, showDiff, send])
  const panel = diffRevision === null ? null
    : <WorkspaceDiffTab threadId={threadId} revision={diffRevision} onRefresh={showDiff} onClose={closeDiff} />
  return { controls, panel }
}
