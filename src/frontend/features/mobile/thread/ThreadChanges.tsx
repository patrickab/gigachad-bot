// The Changes view of a phone thread: the state of its workspace, the actions the factory accepts now (the desktop's rules,
// `ThreadWorkspaceControls`), its preview and its diff with review comments, which go to the thread's agent.
"use client"

import { useEffect, useMemo, useState } from "react"
import { GitBranch, MonitorPlay, RefreshCw } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { StatusDot } from "@/components/ui/StatusDot"
import { formatBranchReview, parseBranchDiff, type BranchDiffFile } from "@/features/editor/diff/branchPatch"
import { useReviewSession } from "@/features/editor/diff/useReviewSession"
import { ACTION_LABELS, ACTION_REQUESTS, LANDING_FAILURES, offeredActions, workspaceStatus, type WorkspaceAction } from "@/features/pi/ThreadWorkspaceControls"
import { useThreadWorkspaceState } from "@/features/threads/threadWorkspace"
import { readThreadWorkspaceDiff, sendToThread, threadWorkspaceResource } from "@/lib/client"
import type { ThreadWorkspace } from "@/lib/domain/threads"
import { cn, describeError } from "@/lib/utils"
import { DiffView } from "../review/DiffView"
import { BottomSheet, EmptyNote, ICON_BUTTON, PRIMARY_BUTTON, QUIET_BUTTON } from "../ui"

const NO_FILES: BranchDiffFile[] = []

/** The workspace's changes, read again when `revision` changes; the shown files stay until the new ones arrive. */
function useWorkspaceFiles(threadId: string, revision: string): { files: BranchDiffFile[] | undefined; error: string | null } {
  const [files, setFiles] = useState<BranchDiffFile[]>()
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    let isCurrent = true
    readThreadWorkspaceDiff(threadId).then(
      (diff) => { if (isCurrent) { setFiles((shown) => parseBranchDiff(diff, shown)); setError(null) } },
      (reason: unknown) => { if (isCurrent) { setFiles((shown) => shown ?? NO_FILES); setError(describeError(reason)) } },
    )
    return () => { isCurrent = false }
  }, [threadId, revision])
  return { files, error }
}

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
        {onPreview && <button type="button" aria-label="Open the app preview" onClick={onPreview} className={ICON_BUTTON}><MonitorPlay className="h-5 w-5" aria-hidden="true" /></button>}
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
  const { files, error } = useWorkspaceFiles(threadId, `${reads}|${isRunning}|${workspace.state}`)
  const shownFiles = files ?? NO_FILES
  const patches = useMemo(() => Object.fromEntries(shownFiles.map((file) => [file.path, file.patch])), [shownFiles])
  const review = useReviewSession(`workspace-diff:${threadId}`, {
    canSend: true,
    format: formatBranchReview,
    send: (text) => sendToThread(threadId, text, [], isRunning ? "steer" : "prompt"),
  }, shownFiles, patches)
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
  if (error) return <ErrorText className="px-4 py-3">{error}</ErrorText>
  if (!workspace) return <EmptyNote>{state ? "This session has no worktree of its own" : "Loading…"}</EmptyNote>
  if (workspace.state === "landed" || workspace.state === "released") {
    return <WorkspaceCard threadId={threadId} workspace={workspace} onPreview={null} onRefresh={() => threadWorkspaceResource(threadId).invalidate()} />
  }
  return <WorkspaceChanges threadId={threadId} workspace={workspace} onPreview={state.preview && onPreview} isRunning={isRunning} />
}
