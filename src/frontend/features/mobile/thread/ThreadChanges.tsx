// The Changes view of a phone thread: the state of its workspace, the actions the factory accepts now (the desktop's rules,
// `features/threads/threadWorkspace`), its preview and its diff with review comments, which go to the thread's agent.
"use client"

import { useCallback, useEffect, useState } from "react"
import { GitBranch, Eye, RefreshCw } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { StatusDot } from "@/components/ui/StatusDot"
import { useBranchDiff, useBranchReview } from "@/features/editor/diff/useBranchDiff"
import { ACTION_LABELS, ACTION_REQUESTS, LANDING_FAILURES, offeredActions, useThreadWorkspaceState, workspaceStatus, type WorkspaceAction } from "@/features/threads/threadWorkspace"
import { readThreadWorkspaceDiff, sendToThread, threadWorkspaceResource } from "@/lib/client"
import type { ThreadWorkspace } from "@/lib/domain/threads"
import { cancelInteraction } from "@/lib/perf"
import { cn, describeError } from "@/lib/utils"
import { DiffView } from "../review/DiffView"
import { BottomSheet, EmptyNote, ICON_BUTTON, PRIMARY_BUTTON, QUIET_BUTTON } from "../ui"

function WorkspaceCard({ threadId, workspace, onRefresh, onPreview }: { threadId: string; workspace: ThreadWorkspace; onRefresh: () => void; onPreview: (() => void) | null }) {
  const [pending, setPending] = useState<WorkspaceAction | null>(null)
  const [isConfirmingMerge, setConfirmingMerge] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const status = workspaceStatus(workspace)
  const landing = workspace.last_land
  const run = async (action: WorkspaceAction) => {
    setPending(action)
    setError(null)
    setConfirmingMerge(false)
    try {
      threadWorkspaceResource(threadId).set(await ACTION_REQUESTS[action](threadId))
    } catch (reason) {
      setError(describeError(reason))
    } finally {
      setPending(null)
    }
  }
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
      {workspace.conflict && <p className="px-1 pt-2 text-xs text-danger">Conflicts in {workspace.conflict.files.join(", ")}</p>}
      {landing && !landing.ok && <p className="px-1 pt-2 text-xs text-danger">Last merge: {LANDING_FAILURES[landing.reason ?? ""] ?? landing.reason}</p>}
      {(workspace.review?.findings ?? []).length > 0 && (
        <ul className="flex list-disc flex-col gap-1 pl-5 pt-2 text-xs text-ink-muted">{workspace.review?.findings.map((finding, index) => <li key={index}>{finding}</li>)}</ul>
      )}
      <ErrorText className="px-1 pt-2">{error}</ErrorText>
      {offeredActions(workspace).length > 0 && (
        <div className="flex gap-2 pt-3">
          {offeredActions(workspace).map((action) => (
            <button key={action} type="button" disabled={pending !== null} onClick={() => action === "merge" ? setConfirmingMerge(true) : void run(action)}
              className={cn(action === "review" ? PRIMARY_BUTTON : QUIET_BUTTON, "flex-1 px-3")}>{ACTION_LABELS[action]}</button>
          ))}
        </div>
      )}
      <BottomSheet title={`Merge into ${workspace.target}?`} isOpen={isConfirmingMerge} onClose={() => setConfirmingMerge(false)}
        footer={<button type="button" onClick={() => void run("merge")} className={cn(PRIMARY_BUTTON, "w-full")}>Merge now</button>}>
        <p className="px-3 pb-2 text-sm text-ink-muted">This skips the review and the checks.</p>
      </BottomSheet>
    </section>
  )
}

function WorkspaceChanges({ threadId, workspace, onPreview, isRunning }: { threadId: string; workspace: ThreadWorkspace; onPreview: (() => void) | null; isRunning: boolean }) {
  const [reads, setReads] = useState(0)
  // A turn that ended changed the files
  const readDiff = useCallback(() => readThreadWorkspaceDiff(threadId), [threadId])
  const { files, error } = useBranchDiff(readDiff, `${reads}|${isRunning}|${workspace.state}`, true)
  const review = useBranchReview(`workspace-diff:${threadId}`, files, {
    canSend: true,
    send: (text) => sendToThread(threadId, text, [], isRunning ? "steer" : "prompt"),
  })
  return (
    <>
      <WorkspaceCard threadId={threadId} workspace={workspace} onPreview={onPreview} onRefresh={() => setReads((count) => count + 1)} />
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
    return <WorkspaceCard threadId={threadId} workspace={workspace} onPreview={null} onRefresh={() => threadWorkspaceResource(threadId).invalidate()} />
  }
  return <WorkspaceChanges threadId={threadId} workspace={workspace} onPreview={state.preview && onPreview} isRunning={isRunning} />
}
