// The Changes view of a phone thread: its workspace's state, steps and actions, the preview, and the diff with review
// comments, which go to the thread's agent.
"use client"

import { useCallback, useEffect, useState } from "react"
import { GitBranch, Eye, RefreshCw } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { StatusDot } from "@/components/ui/StatusDot"
import { useReviewNotes } from "@/features/editor/diff/review"
import { useBranchDiff, useBranchReview } from "@/features/editor/diff/useBranchDiff"
import { ACTION_LABELS, ACTION_REQUESTS, offeredActions, useThreadWorkspaceState, workspaceStatus } from "@/features/threads/threadWorkspace"
import { useThreadFollowUps } from "@/features/threads/useThreadFollowUps"
import { WorkspaceSteps } from "@/features/threads/WorkspaceSteps"
import { workspaceSteps } from "@/features/threads/mergeSteps"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { readThreadWorkspaceDiff, retryThreadWorkspace, threadWorkspaceResource } from "@/lib/client"
import type { ThreadWorkspace, ThreadWorkspaceState } from "@/lib/domain/threads"
import { cancelInteraction } from "@/lib/perf"
import { cn } from "@/lib/utils"
import { DiffView } from "../review/DiffView"
import { BottomSheet, EmptyNote, ICON_BUTTON, PRIMARY_BUTTON, QUIET_BUTTON } from "../ui"

function WorkspaceCard({ threadId, workspace, isRunning, onRefresh, onPreview }: { threadId: string; workspace: ThreadWorkspace; isRunning: boolean; onRefresh: () => void; onPreview: (() => void) | null }) {
  const [isConfirmingMerge, setConfirmingMerge] = useState(false)
  const status = workspaceStatus(workspace)
  const { run, pending: isPending, error } = useAsyncAction(async (request: (threadId: string) => Promise<ThreadWorkspaceState>) => {
    setConfirmingMerge(false)
    threadWorkspaceResource(threadId).set(await request(threadId))
  }, "The workspace action failed")
  return (
    <section aria-label="Workspace" className="m-3 rounded-2xl border border-divider bg-surface p-3">
      <div className="flex items-center gap-2">
        <GitBranch className="ml-1 h-4 w-4 shrink-0 text-ink-subtle" aria-hidden="true" />
        <span className="min-w-0 flex-1">
          <span className="block truncate text-sm text-ink">{workspace.branch}</span>
          <span className="flex items-center gap-1.5 text-xs text-ink-subtle"><StatusDot tone={status.tone} />{status.label} · into {workspace.target}</span>
        </span>
        {onPreview && <button type="button" aria-label="Open the app preview" onClick={onPreview} className={ICON_BUTTON}><Eye className="h-5 w-5" aria-hidden="true" /></button>}
        <button type="button" aria-label="Reload the changes" onClick={onRefresh} className={ICON_BUTTON}><RefreshCw className="h-4 w-4" aria-hidden="true" /></button>
      </div>
      <div className="px-1 pt-3 empty:hidden">
        {workspaceSteps(workspace, isRunning).length > 0 && <WorkspaceSteps threadId={threadId} workspace={workspace} isAgentWorking={isRunning}
          onRetry={() => void run(retryThreadWorkspace)} isRetrying={isPending} />}
      </div>
      <ErrorText className="px-1 pt-2">{error}</ErrorText>
      {offeredActions(workspace).length > 0 && (
        <div className="flex gap-2 pt-3">
          {offeredActions(workspace).map((action) => (
            <button key={action} type="button" disabled={isPending} onClick={() => action === "merge" ? setConfirmingMerge(true) : void run(ACTION_REQUESTS[action])}
              className={cn(action === "review" ? PRIMARY_BUTTON : QUIET_BUTTON, "flex-1 px-3")}>{ACTION_LABELS[action]}</button>
          ))}
        </div>
      )}
      <BottomSheet title={`Merge into ${workspace.target}?`} isOpen={isConfirmingMerge} onClose={() => setConfirmingMerge(false)}
        footer={<button type="button" onClick={() => void run(ACTION_REQUESTS.merge)} className={cn(PRIMARY_BUTTON, "w-full")}>Merge now</button>}>
        <p className="px-3 pb-2 text-sm text-ink-muted">This skips the review and the checks.</p>
      </BottomSheet>
    </section>
  )
}

function WorkspaceChanges({ threadId, workspace, onPreview, isRunning }: { threadId: string; workspace: ThreadWorkspace; onPreview: (() => void) | null; isRunning: boolean }) {
  const [reads, setReads] = useState(0)
  const readDiff = useCallback(() => readThreadWorkspaceDiff(threadId), [threadId])
  // `isRunning` reads again once a turn ended, as it changed the files
  const { files, error } = useBranchDiff(readDiff, `${reads}|${isRunning}|${workspace.state}`, true)
  const followUps = useThreadFollowUps(threadId)
  const review = useBranchReview(useReviewNotes(`workspace-diff:${threadId}`), files, {
    canSend: true,
    send: (text) => followUps.send(text, [], "steer"),
  })
  return (
    <>
      <WorkspaceCard threadId={threadId} workspace={workspace} isRunning={isRunning} onPreview={onPreview} onRefresh={() => setReads((count) => count + 1)} />
      <ErrorText className="px-4 pb-2">{error}</ErrorText>
      <DiffView files={files} review={review} />
    </>
  )
}

export function ThreadChanges({ threadId, isRunning, onPreview }: { threadId: string; isRunning: boolean; onPreview: () => void }) {
  const { state, error } = useThreadWorkspaceState(threadId)
  const workspace = state?.workspace
  const isMerged = workspace?.state === "landed" || workspace?.state === "released"
  const hasNoDiff = error !== null || (state !== null && !workspace) || isMerged
  useEffect(() => {
    if (hasNoDiff) cancelInteraction("open_diff")
  }, [hasNoDiff])
  if (error) return <ErrorText className="px-4 py-3">{error}</ErrorText>
  if (!workspace) return <EmptyNote>{state ? "This session has no worktree of its own" : "Loading…"}</EmptyNote>
  if (isMerged) {
    return <WorkspaceCard threadId={threadId} workspace={workspace} isRunning={isRunning} onPreview={null} onRefresh={() => threadWorkspaceResource(threadId).invalidate()} />
  }
  return <WorkspaceChanges threadId={threadId} workspace={workspace} onPreview={state.preview && onPreview} isRunning={isRunning} />
}
