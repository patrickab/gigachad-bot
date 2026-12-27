// A thread's workspace in the Pi tab's composer row, after the repo label (contract thread-workspaces): a branch icon whose popover
// shows how its work gets to the target, as a chain of steps (`features/threads/WorkspaceSteps`).
// - Beside the icon stands "Read-only" while the session reads the main checkout (contract reading-session), else nothing.
//   Only the live summary's `isReadOnly` says so, never the workspace's state: a session can read while its worktree is open again
// - Reads the thread's shared workspace state (`useThreadWorkspaceState`, one poll per thread); renders nothing without a workspace
// - Reviews and merges are asked for in the chat, so the popover starts none. Only a failed merge can be tried again, with its checks
// - Before the first step it shows branch and target, what is uncommitted or behind, and what the next message does
// - The key `d` (`onToggleDiff`) shows the workspace's changes in the file panel (./useThreadWorkspace), or closes them, until the workspace ended
// - A double-click on the branch name renames the branch (Enter or leaving the field saves, Escape cancels) before the
//   first step: the factory refuses a taken or invalid name
// - The icon turns red on a conflict, a failed merge or a failed full run after the merge: the state the owner must act on, not while
//   the agent is fixing it. It pulses yellow while a review runs or a merge is due, like the session's dot in the inbox, and is
//   a still yellow while it holds uncommitted or unmerged work, also during a turn; its label says which
// - During a merge and the full run after it, a circle around the icon fills with their gates
// - An action's answer is the whole state, `set` on the shared resource so every reader sees it at once; a refusal (the route's
//   `detail.message`) opens the details and shows until the workspace's state changes
// - Rendered by ./useThreadWorkspace, which `PiTab.tsx`'s `ThreadTab` puts into the composer's leading row
"use client"

import { GitBranch } from "lucide-react"
import { useEffect, useRef, useState } from "react"
import { usePlainKeys } from "@/hooks/usePlainKeys"
import { PillPopover, usePillPopover } from "@/components/ui/PillPopover"
import { useAgentWindow } from "@/features/factory/panel/agentWindow"
import { useThreadWorkspaceState, workspaceJob, workspaceStatus } from "@/features/threads/threadWorkspace"
import { LoadingCircle } from "@/features/threads/WorkspaceProgress"
import { WorkspaceSteps } from "@/features/threads/WorkspaceSteps"
import { workspaceSteps } from "@/features/threads/mergeSteps"
import { useThreadSelector } from "@/features/threads/useThread"
import { renameThreadWorkspace, retryThreadWorkspace, threadWorkspaceResource, type LiveThreadState } from "@/lib/client"
import type { ThreadWorkspace, ThreadWorkspaceState } from "@/lib/domain/threads"
import { cn, describeError } from "@/lib/utils"

/** A merged workspace's kept branch: commits or files, the backend does not say which. */
const LEFTOVER_LABEL = "holds work that is not merged"

const DIFF_KEY = "d"

/** A refused action, shown while the workspace is still in the state it was refused in. */
interface Refusal {
  action: "Merge" | "Rename"
  message: string
  state: ThreadWorkspace["state"]
}

const selectIsReadOnly = (state: LiveThreadState) => state.summary?.isReadOnly ?? null
const selectIsRunning = (state: LiveThreadState) => state.summary?.status === "running"

interface ThreadWorkspaceControlsProps {
  threadId: string
  /** Show the workspace's changes, or close them while they are in front. */
  onToggleDiff: () => void
}

/** Listens for `shortcuts` while mounted. */
function WorkspaceKeys({ shortcuts }: { shortcuts: Record<string, () => void> }) {
  usePlainKeys(shortcuts)
  return null
}

/** What the trigger's label adds to the status: work that is not on the target yet. */
function openWorkLabel({ state, has_uncommitted_changes: isUncommitted, has_unmerged_work: isUnmerged }: ThreadWorkspace): string {
  if (isUncommitted) return ", uncommitted changes"
  if (!isUnmerged) return ""
  return state === "landed" ? `, ${LEFTOVER_LABEL}` : ", not merged"
}

/** The thread's workspace state and steps; nothing while it has no workspace or before its first read. */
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
  const isFilling = workspace.state === "landing" || workspace.full_run?.state === "running"
  const iconColor = status.tone === "error" ? "text-danger"
    : workspaceJob(workspace) ? cn("text-warning", !isFilling && "animate-pulse")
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
      triggerContent={<span className="relative flex">
        <GitBranch aria-hidden className={cn("h-3.5 w-3.5", iconColor)} />
        {isFilling && <LoadingCircle progress={workspace.gate_progress ?? null} className="pointer-events-none absolute left-1/2 top-1/2 h-6 w-6 -translate-x-1/2 -translate-y-1/2" />}
      </span>}
      triggerClassName="w-7 shrink-0 justify-center px-0"
      label="Workspace"
      portal="trigger"
      align="center"
      panelClassName={cn("max-w-[90vw] max-h-[min(70vh,36rem,var(--panel-space))] overflow-y-auto p-3", hasSteps ? "w-96" : "w-max sm:max-w-96")}
    >
      {shownRefusal && <p role="alert" className="mb-2.5 text-xs text-danger">{shownRefusal.action} refused: {shownRefusal.message}</p>}
      {hasSteps
        ? <WorkspaceSteps threadId={threadId} workspace={workspace} isAgentWorking={isAgentWorking} onRetry={() => void retry()} isRetrying={isRetrying} onOpenFixTask={openFixTask ?? undefined} />
        : <WorkspaceStart workspace={workspace} isReadOnly={isReadOnly === true} onRename={(branch) => void request("Rename", () => renameThreadWorkspace(threadId, branch))} />}
    </PillPopover>
    {isReadOnly && <span className="whitespace-nowrap pr-2 text-xs text-ink-muted">Read-only</span>}
  </div>
}

/** A workspace before its first review or merge: branch and target, its open work, and what the next message does where that is not going on in the worktree. */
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

/** The branch name; a double-click makes the text itself editable (no layout change): blur or Enter renames, Escape cancels. */
function BranchName({ branch, onRename }: { branch: string; onRename: (branch: string) => void }) {
  const ref = useRef<HTMLSpanElement>(null)
  const [editing, setEditing] = useState(false)
  // A new key after each edit remounts the span, discarding the typed text React does not track
  const [round, setRound] = useState(0)
  const active = useRef(false)
  useEffect(() => {
    const node = ref.current
    if (!editing || !node) return
    node.focus()
    const range = document.createRange()
    range.selectNodeContents(node)
    const selection = window.getSelection()
    selection?.removeAllRanges()
    selection?.addRange(range)
  }, [editing])
  const finish = (save: boolean) => {
    const node = ref.current
    // Enter finishes and the remount may blur again: only the first finish counts
    if (!active.current) return
    active.current = false
    const name = node?.textContent?.trim() ?? ""
    setEditing(false)
    setRound((value) => value + 1)
    if (save && name && name !== branch) onRename(name)
  }
  return (
    <span
      key={round}
      ref={ref}
      role={editing ? "textbox" : undefined}
      aria-label={editing ? "Branch name" : undefined}
      contentEditable={editing ? "plaintext-only" : undefined}
      suppressContentEditableWarning
      spellCheck={false}
      onDoubleClick={() => { active.current = true; setEditing(true) }}
      onBlur={() => editing && finish(true)}
      onKeyDown={(event) => {
        if (!editing) return
        event.stopPropagation()
        if (event.key === "Enter") { event.preventDefault(); finish(true) }
        if (event.key === "Escape") { event.preventDefault(); finish(false) }
      }}
      className="outline-none"
    >{branch}</span>
  )
}
