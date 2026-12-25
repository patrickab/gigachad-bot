// A thread's workspace in the Pi tab's composer row, after the repo label (contract thread-workspaces): a branch icon whose popover
// holds the workspace's state, details and the actions Diff, "Review, fix & merge" and "Merge now".
// - Beside the icon stands where the session is (contract reading-session): "Worktree", or "Read-only" while it reads the main checkout.
//   Only the live summary's `isReadOnly` says so, never the workspace's state: a session can read while its worktree is open again
// - Reads the thread's shared workspace state (`useThreadWorkspaceState`, one poll per thread); renders nothing without a workspace
// - Diff (`onDiff`) shows the workspace's changes in the file panel (./useThreadWorkspace) until the workspace ended
// - "Merge now" skips review and gates; the backend waits for a running turn first
// - Offers only what the factory accepts: the review while `open`, "Merge now" while `open` or `conflict`, nothing while a review or landing
//   runs, while a follow-up is pending or once the workspace ended (`landed`, `released`)
// - A pending follow-up (`follow_up`, contract workspace-follow-ups: the backend goes on by itself) is named in the label and the
//   details, the fix of a failed merge with its attempt
// - The details list the sessions a pending merge waits for (`waits_for`, contract central-worktree-rule); an empty list does not mean
//   that none works, as the engine may not have answered
// - The review is started by the thread's agent (its tool `review_fix_merge`), so the popover closes and the chat shows what follows; the backend
//   hands the findings to the agent
// - A successful merge with a `last_land.detail` left work on the branch: the details say so
// - A double-click on the branch name renames the branch (Enter or leaving the field saves, Escape cancels) while the workspace is
//   `open` or `conflict`: the factory refuses a taken or invalid name
// - The icon turns red on a conflict, a failed merge or a failed full run after the merge: the state the owner must act on, not while
//   the agent is fixing it
// - A failed full run names the factory's fix task, which opens in the floating agent window (`features/factory-panel/agentWindow`); without a window host
//   it is plain text
// - An action's answer is the whole state, `set` on the shared resource so every reader sees it at once; a refusal (the route's
//   `detail.message`) opens the details and shows until the workspace's state changes
// - Rendered by ./useThreadWorkspace, which `PiTab.tsx`'s `ThreadTab` puts into the composer's leading row
"use client"

import { GitBranch } from "lucide-react"
import { useEffect, useRef, useState } from "react"
import { PillPopover, usePillPopover } from "@/components/ui/PillPopover"
import type { StatusTone } from "@/components/ui/StatusDot"
import { useThreadWorkspaceState } from "@/features/threads/threadWorkspace"
import { useThreadSelector } from "@/features/threads/useThread"
import { landThreadWorkspace, renameThreadWorkspace, reviewThreadWorkspace, threadWorkspaceResource, type LiveThreadState } from "@/lib/client"
import type { ThreadWorkspace, ThreadWorkspaceState } from "@/lib/domain/threads"
import { cn, describeError } from "@/lib/utils"
import { useAgentWindow } from "@/features/factory-panel/agentWindow"

export type WorkspaceAction = "review" | "merge"
type FullRun = NonNullable<ThreadWorkspace["full_run"]>
type FollowUp = NonNullable<ThreadWorkspace["follow_up"]>
type WorkingSession = FollowUp["waits_for"][number]

export const ACTION_REQUESTS: Record<WorkspaceAction, (threadId: string) => Promise<ThreadWorkspaceState>> = {
  review: reviewThreadWorkspace,
  merge: landThreadWorkspace,
}

export const ACTION_LABELS: Record<WorkspaceAction | "rename", string> = { review: "Review, fix & merge", merge: "Merge now", rename: "Rename" }

/** Why a landing failed, by the factory's `last_land.reason`. */
export const LANDING_FAILURES: Record<string, string> = {
  conflict: "conflicts with the target",
  gates: "the gates failed",
  empty: "nothing to merge",
  moved: "the target moved",
  failed: "the landing failed",
}

/** Fix turns the backend tries per merge (contract workspace-follow-ups). */
const MAX_FIX_ATTEMPTS = 2

const SHORT_COMMIT_LENGTH = 7

const FIX_TASK_LINK_CLASS = "rounded text-left break-words text-ink underline-offset-2 hover:underline focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"

const ACTION_BUTTON_CLASS = "h-7 whitespace-nowrap rounded-full px-2 text-xs text-ink-muted transition-colors hover:bg-hover hover:text-ink focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-divider-strong disabled:pointer-events-none disabled:opacity-40"

interface WorkspaceStatus {
  label: string
  tone: StatusTone
}

/** A merged workspace's status by its full run; the merge itself stands whatever the run says. */
const FULL_RUN_STATUS: Record<FullRun["state"], WorkspaceStatus> = {
  running: { label: "merged, full run running", tone: "active" },
  passed: { label: "merged, full run passed", tone: "done" },
  failed: { label: "merged, full run failed", tone: "error" },
  error: { label: "merged, full run could not run", tone: "attention" },
}

/** A refused action, shown while the workspace is still in the state it was refused in. */
interface Refusal {
  action: WorkspaceAction | "rename"
  message: string
  state: ThreadWorkspace["state"]
}

/** The one thing the owner must know first, as the bar's short label. */
export function workspaceStatus(workspace: ThreadWorkspace): WorkspaceStatus {
  if (workspace.follow_up) return workspace.follow_up.kind === "merge" ? { label: "merge scheduled", tone: "landing" } : { label: "fixing merge", tone: "active" }
  switch (workspace.state) {
    case "landed": return workspace.full_run ? FULL_RUN_STATUS[workspace.full_run.state] : { label: "merged", tone: "done" }
    case "released": return { label: "parked", tone: "idle" }
    case "landing": return { label: "merging", tone: "landing" }
    case "reviewing": return { label: "reviewing", tone: "landing" }
    case "conflict": return { label: "conflict", tone: "error" }
    case "open": return openWorkspaceStatus(workspace)
  }
}

function openWorkspaceStatus(workspace: ThreadWorkspace): WorkspaceStatus {
  const { last_land: lastLanding, review } = workspace
  if (lastLanding && !lastLanding.ok) return { label: "merge failed", tone: "error" }
  if (review?.state === "done") return review.verdict === "approve" ? { label: "approved", tone: "ready" } : { label: "changes requested", tone: "attention" }
  if (workspace.behind > 0) return { label: `${workspace.behind} behind`, tone: "idle" }
  return { label: "open", tone: "idle" }
}

/** The actions the factory accepts in the workspace's state. */
export function offeredActions(workspace: ThreadWorkspace): WorkspaceAction[] {
  if (workspace.follow_up) return []
  if (workspace.state === "open") return ["review", "merge"]
  if (workspace.state === "conflict") return ["merge"]
  return []
}

/** What the user's next message does where that is not simply going on in the worktree. */
function nextMessageNote(workspace: ThreadWorkspace, isReadOnly: boolean): string | null {
  switch (workspace.state) {
    case "landing": return "The next message is answered from the main checkout, read-only, and does not delay the merge."
    case "landed": return "The next message is answered from the main checkout, read-only. For a change the agent opens a fresh worktree."
    case "released": return "Its folder was freed. The next message continues on this branch. A fresh worktree opens for it."
    default: return isReadOnly ? "When no turn runs, the next message takes the agent back into the worktree." : null
  }
}

const selectIsReadOnly = (state: LiveThreadState) => state.summary?.isReadOnly ?? null

interface ThreadWorkspaceControlsProps {
  threadId: string
  /** Show the workspace's changes. */
  onDiff: () => void
}

/** The thread's workspace state and actions; nothing while it has no workspace or before its first read. */
export function ThreadWorkspaceControls({ threadId, onDiff }: ThreadWorkspaceControlsProps) {
  const { state } = useThreadWorkspaceState(threadId)
  const isReadOnly = useThreadSelector(threadId, selectIsReadOnly)
  const popover = usePillPopover()
  const [pendingAction, setPendingAction] = useState<WorkspaceAction | null>(null)
  const [refusal, setRefusal] = useState<Refusal | null>(null)
  const workspace = state?.workspace
  if (!workspace) return null

  const status = workspaceStatus(workspace)
  const shownRefusal = refusal?.state === workspace.state ? refusal : null
  const run = async (action: WorkspaceAction) => {
    setPendingAction(action)
    setRefusal(null)
    try {
      threadWorkspaceResource(threadId).set(await ACTION_REQUESTS[action](threadId))
      if (action === "review") popover.close()
    } catch (error) {
      setRefusal({ action, message: describeError(error), state: workspace.state })
      popover.show()
    } finally {
      setPendingAction(null)
    }
  }

  const rename = async (branch: string) => {
    setRefusal(null)
    try {
      threadWorkspaceResource(threadId).set(await renameThreadWorkspace(threadId, branch))
    } catch (error) {
      setRefusal({ action: "rename", message: describeError(error), state: workspace.state })
    }
  }

  const isEnded = workspace.state === "landed" || workspace.state === "released"
  const showDiff = () => {
    popover.close()
    onDiff()
  }
  return <div className="flex shrink-0 items-center">
    <PillPopover
      popover={popover}
      triggerLabel={`Workspace ${workspace.branch}: ${status.label}`}
      triggerContent={<GitBranch aria-hidden className={cn("h-3.5 w-3.5", status.tone === "error" && "text-danger")} />}
      triggerClassName="w-7 shrink-0 justify-center px-0"
      label="Workspace"
      portal="trigger"
      align="center"
      panelClassName="w-max max-w-[min(90vw,24rem)] max-h-[min(70vh,32rem)] overflow-y-auto p-3"
    >
      <WorkspaceDetails threadId={threadId} workspace={workspace} isReadOnly={isReadOnly === true} refusal={shownRefusal} onRename={rename} />
      {workspace.full_run && <FullRunDetails fullRun={workspace.full_run} onFixTaskOpened={popover.close} />}
      {(!isEnded || offeredActions(workspace).length > 0) && <div className="mt-3 flex items-center gap-1 border-t border-divider pt-2">
        {!isEnded && <button type="button" onClick={showDiff} className={ACTION_BUTTON_CLASS}>Diff</button>}
        {offeredActions(workspace).map((action) => (
          <button key={action} type="button" onClick={() => run(action)} disabled={pendingAction !== null} className={ACTION_BUTTON_CLASS}>
            {ACTION_LABELS[action]}
          </button>
        ))}
      </div>}
    </PillPopover>
    {isReadOnly !== null && <span className="whitespace-nowrap pr-2 text-xs text-ink-muted">{isReadOnly ? "Read-only" : "Worktree"}</span>}
  </div>
}

interface WorkspaceDetailsProps {
  threadId: string
  workspace: ThreadWorkspace
  isReadOnly: boolean
  refusal: Refusal | null
  onRename: (branch: string) => void
}

/** Everything the owner may need: branch and target, what the next message does, how far behind, the conflict, what a pending merge waits for, the review, the last landing, a refusal. */
function WorkspaceDetails({ threadId, workspace, isReadOnly, refusal, onRename }: WorkspaceDetailsProps) {
  const { conflict, review, follow_up: followUp, last_land: lastLanding } = workspace
  const messageNote = nextMessageNote(workspace, isReadOnly)
  const isEnded = workspace.state === "landed" || workspace.state === "released"
  const isRenamable = workspace.state === "open" || workspace.state === "conflict"
  return (
    <div className="space-y-2.5 text-xs text-ink-muted">
      <p className="break-all text-ink">
        {isRenamable ? <BranchName branch={workspace.branch} onRename={onRename} /> : workspace.branch} → {workspace.target}
      </p>
      {refusal && <p role="alert" className="text-danger">{ACTION_LABELS[refusal.action]} refused: {refusal.message}</p>}
      {workspace.state === "landing" && <p>Merging into {workspace.target}…</p>}
      {messageNote && <p>{messageNote}</p>}
      {!isEnded && workspace.behind > 0 && <p>{workspace.behind} commits behind {workspace.target}</p>}
      {conflict && <div>
        <p>Conflicts with {conflict.target} in:</p>
        <ul className="mt-1 space-y-0.5 font-mono text-ink">
          {conflict.files.map((file) => <li key={file} className="break-all">{file}</li>)}
        </ul>
      </div>}
      {followUp && <FollowUpDetails followUp={followUp} threadId={threadId} />}
      {review?.state === "running" && <p>Review running…</p>}
      {review?.state === "done" && <div>
        <p className="text-ink">Review: {review.verdict === "approve" ? "approved" : "changes requested"}</p>
        {!review.has_brief && <p>Reviewed without the agent&apos;s brief.</p>}
        {review.findings.length > 0 && <ul className="mt-1 list-disc space-y-0.5 pl-4">
          {review.findings.map((finding, index) => <li key={index}>{finding}</li>)}
        </ul>}
      </div>}
      {lastLanding?.ok && lastLanding.commit && <p>Merged as <span className="font-mono text-ink">{lastLanding.commit.slice(0, SHORT_COMMIT_LENGTH)}</span></p>}
      {lastLanding?.ok && lastLanding.detail && <p className="break-words text-ink">Not everything was merged: {lastLanding.detail}</p>}
      {lastLanding && !lastLanding.ok && <div>
        <p className="text-danger">Merge failed: {LANDING_FAILURES[lastLanding.reason ?? ""] ?? lastLanding.reason}</p>
        {lastLanding.detail && <pre className="mt-1 max-h-40 overflow-auto whitespace-pre-wrap break-words rounded-md bg-surface-elevated p-2 font-mono text-[11px] text-ink">{lastLanding.detail}</pre>}
      </div>}
    </div>
  )
}

/** What the backend does next by itself, and the sessions it waits for as far as they are known. */
function FollowUpDetails({ followUp, threadId }: { followUp: FollowUp; threadId: string }) {
  const isWaitingForSessions = followUp.waits_for.length > 0
  const sessions = isWaitingForSessions && <ul className="mt-1 list-disc space-y-0.5 pl-4 text-ink">
    {followUp.waits_for.map((session) => <li key={session.thread_id} className="break-words">{workingSessionName(session, threadId)}</li>)}
  </ul>
  if (followUp.kind === "fix") return (
    <div>
      <p>The agent is fixing the failed merge (attempt {followUp.attempt} of {MAX_FIX_ATTEMPTS}); the merge is tried again by itself{isWaitingForSessions ? " once these sessions are idle:" : "."}</p>
      {sessions}
    </div>
  )
  if (!isWaitingForSessions) return <p>The merge starts once the agent&apos;s turn ends; a message to the agent delays it until it answered, and it holds the merge if you object.</p>
  return (
    <div>
      <p>The merge waits and starts by itself once these sessions are idle:</p>
      {sessions}
      <p className="mt-1">A message to the agent delays it until it answered, and it holds the merge if you object.</p>
    </div>
  )
}

function workingSessionName(session: WorkingSession, shownThreadId: string): string {
  const name = session.thread_id === shownThreadId ? "This session" : session.title || "Untitled session"
  return session.is_side_question ? `${name} (side question)` : name
}

/** The full gates on the merged commit: their state, what failed and the task that repairs it. */
function FullRunDetails({ fullRun, onFixTaskOpened }: { fullRun: FullRun; onFixTaskOpened: () => void }) {
  const openAgentWindow = useAgentWindow()
  const { state, failing, fix_task: fixTask } = fullRun
  const openFixTask = (taskId: string) => {
    onFixTaskOpened()
    openAgentWindow?.(`coder:${taskId}`)
  }
  return (
    <div className="mt-2.5 space-y-1 text-xs text-ink-muted">
      {state === "running" && <p>Full run running…</p>}
      {state === "passed" && <p>Full run passed</p>}
      {state === "failed" && <p className="text-danger">Full run failed</p>}
      {state === "error" && <p className="text-ink">Full run could not run</p>}
      {failing && <pre className="max-h-40 overflow-auto whitespace-pre-wrap break-words rounded-md bg-surface-elevated p-2 font-mono text-[11px] text-ink">{failing}</pre>}
      {fixTask && <p>
        Fix task: {openAgentWindow
          ? <button type="button" onClick={() => openFixTask(fixTask.id)} className={FIX_TASK_LINK_CLASS}>{fixTask.title}</button>
          : <span className="text-ink">{fixTask.title}</span>}
      </p>}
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
