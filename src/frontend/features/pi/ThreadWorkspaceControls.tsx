// A thread's workspace in the composer's row: a branch icon whose popover shows how its work gets to the target.
// - Data: the thread's shared workspace state; "Read-only" comes from the live summary alone
// - Actions: show the diff (`d`), rename the branch before its first step (double-click), retry a failed merge.
//   Reviews and merges are asked for in the chat
"use client"

import { GitBranch } from "lucide-react"
import { useEffect, useRef, useState } from "react"
import { usePlainKeys } from "@/hooks/usePlainKeys"
import { ErrorText } from "@/components/ui/ErrorText"
import { PillPopover, usePillPopover } from "@/components/ui/PillPopover"
import { useAgentWindow } from "@/features/factory/panel/agentWindow"
import { useThreadWorkspaceState, workspaceJob, workspaceStatus } from "@/features/threads/threadWorkspace"
import { WorkspaceSteps } from "@/features/threads/WorkspaceSteps"
import { workspaceSteps } from "@/features/threads/mergeSteps"
import { useThreadSelector } from "@/features/threads/useThread"
import { renameThreadWorkspace, retryThreadWorkspace, threadWorkspaceResource, type LiveThreadState } from "@/lib/client"
import type { ThreadWorkspace, ThreadWorkspaceState } from "@/lib/domain/threads"
import { cn, describeError } from "@/lib/utils"

// The answer does not say whether commits or files are left over
const LEFTOVER_LABEL = "holds work that is not merged"

const DIFF_KEY = "d"

interface Refusal {
  action: "Merge" | "Rename"
  message: string
  state: ThreadWorkspace["state"]
}

// A session can read while its worktree is open again, so the workspace's state does not tell
const selectIsReadOnly = (state: LiveThreadState) => state.summary?.isReadOnly ?? null
const selectIsRunning = (state: LiveThreadState) => state.summary?.status === "running"

interface ThreadWorkspaceControlsProps {
  threadId: string
  onToggleDiff: () => void
}

function WorkspaceKeys({ shortcuts }: { shortcuts: Record<string, () => void> }) {
  usePlainKeys(shortcuts)
  return null
}

function openWorkLabel({ state, has_uncommitted_changes: isUncommitted, has_unmerged_work: isUnmerged }: ThreadWorkspace): string {
  if (isUncommitted) return ", uncommitted changes"
  if (!isUnmerged) return ""
  return state === "landed" ? `, ${LEFTOVER_LABEL}` : ", not merged"
}

/** Nothing while the thread has no workspace or before its first read. */
export function ThreadWorkspaceControls({ threadId, onToggleDiff }: ThreadWorkspaceControlsProps) {
  const { state } = useThreadWorkspaceState(threadId)
  const isReadOnly = useThreadSelector(threadId, selectIsReadOnly)
  const isAgentWorking = useThreadSelector(threadId, selectIsRunning) === true
  const openAgentWindow = useAgentWindow()
  const popover = usePillPopover()
  const [isRetrying, setRetrying] = useState(false)
  const [refusal, setRefusal] = useState<Refusal | null>(null)
  const workspace = state?.workspace
  if (!workspace) return null

  const status = workspaceStatus(workspace)
  const iconColor = status.tone === "error" ? "text-danger"
    : workspaceJob(workspace) ? "text-warning animate-pulse"
    : (workspace.has_uncommitted_changes || workspace.has_unmerged_work) && "text-warning"
  const shownRefusal = refusal?.state === workspace.state ? refusal : null
  const request = async (action: Refusal["action"], send: () => Promise<ThreadWorkspaceState>) => {
    setRefusal(null)
    try {
      threadWorkspaceResource(threadId).set(await send())
    } catch (error) {
      setRefusal({ action, message: describeError(error), state: workspace.state })
      popover.show()
    }
  }
  const retry = async () => {
    setRetrying(true)
    await request("Merge", () => retryThreadWorkspace(threadId))
    setRetrying(false)
  }
  const openFixTask = openAgentWindow && ((taskId: string) => {
    popover.close()
    openAgentWindow(`coder:${taskId}`)
  })
  const toggleDiff = () => {
    popover.close()
    onToggleDiff()
  }
  const isEnded = workspace.state === "landed" || workspace.state === "released"
  const hasSteps = workspaceSteps(workspace, isAgentWorking).length > 0
  return <div className="flex shrink-0 items-center">
    <WorkspaceKeys shortcuts={isEnded ? {} : { [DIFF_KEY]: toggleDiff }} />
    <PillPopover
      popover={popover}
      triggerLabel={`Workspace ${workspace.branch}: ${status.label}${openWorkLabel(workspace)}`}
      triggerContent={<GitBranch aria-hidden className={cn("h-3.5 w-3.5", iconColor)} />}
      triggerClassName="w-7 shrink-0 justify-center px-0"
      label="Workspace"
      portal="trigger"
      align="center"
      panelClassName={cn("max-w-[90vw] max-h-[min(70vh,36rem,var(--panel-space))] overflow-y-auto p-3", hasSteps ? "w-96" : "w-max sm:max-w-96")}
    >
      <ErrorText className="mb-2.5">{shownRefusal && `${shownRefusal.action} refused: ${shownRefusal.message}`}</ErrorText>
      {hasSteps
        ? <WorkspaceSteps threadId={threadId} workspace={workspace} isAgentWorking={isAgentWorking} onRetry={() => void retry()} isRetrying={isRetrying} onOpenFixTask={openFixTask ?? undefined} />
        : <WorkspaceStart workspace={workspace} isReadOnly={isReadOnly === true} onRename={(branch) => void request("Rename", () => renameThreadWorkspace(threadId, branch))} />}
    </PillPopover>
    {isReadOnly && <span className="whitespace-nowrap pr-2 text-xs text-ink-muted">Read-only</span>}
  </div>
}

/** A workspace before its first review or merge. */
function WorkspaceStart({ workspace, isReadOnly, onRename }: { workspace: ThreadWorkspace; isReadOnly: boolean; onRename: (branch: string) => void }) {
  const { branch, target, state, behind } = workspace
  return (
    <div className="space-y-2.5 text-xs text-ink-muted">
      <p className="break-all text-ink">{state === "open" ? <BranchName branch={branch} onRename={onRename} /> : branch} → {target}</p>
      {workspace.has_uncommitted_changes && <p>Uncommitted changes in the worktree</p>}
      {!workspace.has_uncommitted_changes && workspace.has_unmerged_work && <p>Committed, not yet merged into {target}</p>}
      {state !== "released" && behind > 0 && <p>{behind} commits behind {target}</p>}
      {state === "released" && <p>Its folder was freed. The next message continues on this branch. A fresh worktree opens for it.</p>}
      {state !== "released" && isReadOnly && <p>When no turn runs, the next message takes the agent back into the worktree.</p>}
    </div>
  )
}

/** The branch name, editable in place on a double-click: blur or Enter renames, Escape cancels. */
function BranchName({ branch, onRename }: { branch: string; onRename: (branch: string) => void }) {
  const ref = useRef<HTMLSpanElement>(null)
  const [isEditing, setEditing] = useState(false)
  useEffect(() => {
    const node = ref.current
    if (!isEditing || !node) return
    node.focus()
    const range = document.createRange()
    range.selectNodeContents(node)
    const selection = window.getSelection()
    selection?.removeAllRanges()
    selection?.addRange(range)
  }, [isEditing])
  return (
    <span
      ref={ref}
      role={isEditing ? "textbox" : undefined}
      aria-label={isEditing ? "Branch name" : undefined}
      contentEditable={isEditing ? "plaintext-only" : undefined}
      suppressContentEditableWarning
      spellCheck={false}
      onDoubleClick={() => setEditing(true)}
      onBlur={(event) => {
        if (!isEditing) return
        const name = event.currentTarget.textContent?.trim() ?? ""
        // React does not track typed text; the branch is the only child, so it can be written back
        event.currentTarget.textContent = branch
        setEditing(false)
        if (name && name !== branch) onRename(name)
      }}
      onKeyDown={(event) => {
        if (!isEditing) return
        event.stopPropagation()
        if (event.key !== "Enter" && event.key !== "Escape") return
        event.preventDefault()
        if (event.key === "Escape") event.currentTarget.textContent = branch
        event.currentTarget.blur()
      }}
      className="outline-none"
    >{branch}</span>
  )
}
