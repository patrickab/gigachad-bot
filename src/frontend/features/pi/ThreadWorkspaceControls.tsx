// A thread's workspace in the Pi tab's composer row, after the repo label (contract thread-workspaces): a branch icon whose popover
// holds the workspace's state, details and the actions Diff, "Review, fix & merge" and "Merge now".
// - Beside the icon stands "Read-only" while the session reads the main checkout (contract reading-session), else nothing.
//   Only the live summary's `isReadOnly` says so, never the workspace's state: a session can read while its worktree is open again
// - Reads the thread's shared workspace state (`useThreadWorkspaceState`, one poll per thread); renders nothing without a workspace
// - Diff (`onDiff`) shows the workspace's changes in the file panel (./useThreadWorkspace) until the workspace ended; its key
//   (`onToggleDiff`) also closes them again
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
//   the agent is fixing it. Else it pulses yellow while a review or merge runs or is due, like the session's dot in the inbox, and is
//   a still yellow while it holds uncommitted or unmerged work, also during a turn; label and details say which
// - A failed full run names the factory's fix task, which opens in the floating agent window (`features/factory/panel/agentWindow`); without a window host
//   it is plain text
// - An action's answer is the whole state, `set` on the shared resource so every reader sees it at once; a refusal (the route's
//   `detail.message`) opens the details and shows until the workspace's state changes
// - Rendered by ./useThreadWorkspace, which `PiTab.tsx`'s `ThreadTab` puts into the composer's leading row
"use client"

import { GitBranch } from "lucide-react"
import { useEffect, useRef, useState } from "react"
import { useTabActive } from "@/contexts/TabContext"
import { useEventListener } from "@/hooks/useEventListener"
import { PillPopover, usePillPopover } from "@/components/ui/PillPopover"
import { ACTION_LABELS, ACTION_REQUESTS, LANDING_FAILURES, offeredActions, useThreadWorkspaceState, workspaceJob, workspaceStatus, type WorkspaceAction } from "@/features/threads/threadWorkspace"
import { useThreadSelector } from "@/features/threads/useThread"
import { renameThreadWorkspace, threadWorkspaceResource, type LiveThreadState } from "@/lib/client"
import type { ThreadWorkspace } from "@/lib/domain/threads"
import { cn, describeError, isEditableTarget } from "@/lib/utils"
import { useAgentWindow } from "@/features/factory/panel/agentWindow"

type FullRun = NonNullable<ThreadWorkspace["full_run"]>
type FollowUp = NonNullable<ThreadWorkspace["follow_up"]>
type WorkingSession = FollowUp["waits_for"][number]

/** Fix turns the backend tries per merge (contract workspace-follow-ups). */
const MAX_FIX_ATTEMPTS = 2

const SHORT_COMMIT_LENGTH = 7

/** A merged workspace's kept branch: commits or files, the backend does not say which. */
const LEFTOVER_LABEL = "holds work that is not merged"

const FIX_TASK_LINK_CLASS = "rounded text-left break-words text-ink underline-offset-2 hover:underline"

/** The key of each action, heard only while the popover is open: a stray key must not start a merge. The diff's key is harmless and always heard. */
const ACTION_KEYS: Record<WorkspaceAction, string> = { review: "r", merge: "m" }
const DIFF_KEY = "d"

const ACTION_BUTTON_CLASS = "h-7 whitespace-nowrap rounded-full px-2 text-xs text-ink-muted transition-colors hover:bg-hover hover:text-ink focus-visible:outline-2 focus-visible:outline-offset-2 disabled:pointer-events-none disabled:opacity-40"

/** A refused action, shown while the workspace is still in the state it was refused in. */
interface Refusal {
  action: WorkspaceAction | "rename"
  message: string
  state: ThreadWorkspace["state"]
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
  /** Show the changes, or close them while they are in front. */
  onToggleDiff: () => void
}

/** A dialog or picker on display; those of background tabs stay mounted below a `hidden` element. */
function isDialogOpen(): boolean {
  return Array.from(document.querySelectorAll('[aria-modal="true"], [data-floating-picker]')).some((dialog) => !dialog.closest("[hidden]"))
}

/** Runs the shortcut of the key pressed, unless a modifier is held, the key is typed into a text field or a modal dialog is open. */
function WorkspaceKeys({ shortcuts }: { shortcuts: Record<string, () => void> }) {
  const isTabActive = useTabActive()
  useEventListener("window", "keydown", (event) => {
    const run = shortcuts[event.key.toLowerCase()]
    if (!run || event.ctrlKey || event.metaKey || event.altKey || event.shiftKey || event.repeat || event.isComposing) return
    if (isEditableTarget(event.target, { includeSelect: true }) || isDialogOpen()) return
    event.preventDefault()
    run()
  }, { active: isTabActive })
  return null
}

/** The thread's workspace state and actions; nothing while it has no workspace or before its first read. */
export function ThreadWorkspaceControls({ threadId, onDiff, onToggleDiff }: ThreadWorkspaceControlsProps) {
  const { state } = useThreadWorkspaceState(threadId)
  const isReadOnly = useThreadSelector(threadId, selectIsReadOnly)
  const popover = usePillPopover()
  const [pendingAction, setPendingAction] = useState<WorkspaceAction | null>(null)
  const [refusal, setRefusal] = useState<Refusal | null>(null)
  const workspace = state?.workspace
  if (!workspace) return null

  const status = workspaceStatus(workspace)
  const iconColor = status.tone === "error" ? "text-danger"
    : workspaceJob(workspace) ? "text-warning animate-pulse"
    : (workspace.has_uncommitted_changes || workspace.has_unmerged_work) && "text-warning"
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
  const toggleDiff = () => {
    popover.close()
    onToggleDiff()
  }
  // Keys of the offered actions, none while an action runs: the buttons are disabled then too
  const shortcuts: Record<string, () => void> = {}
  if (!isEnded && pendingAction === null) shortcuts[DIFF_KEY] = toggleDiff
  if (popover.open && pendingAction === null) {
    for (const action of offeredActions(workspace)) shortcuts[ACTION_KEYS[action]] = () => void run(action)
  }
  return <div className="flex shrink-0 items-center">
    <WorkspaceKeys shortcuts={shortcuts} />
    <PillPopover
      popover={popover}
      triggerLabel={`Workspace ${workspace.branch}: ${status.label}${workspace.has_uncommitted_changes ? ", uncommitted changes" : workspace.has_unmerged_work ? (workspace.state === "landed" ? `, ${LEFTOVER_LABEL}` : ", not merged") : ""}`}
      triggerContent={<GitBranch aria-hidden className={cn("h-3.5 w-3.5", iconColor)} />}
      triggerClassName="w-7 shrink-0 justify-center px-0"
      label="Workspace"
      portal="trigger"
      align="center"
      panelClassName="w-max max-w-[min(90vw,24rem)] max-h-[min(70vh,32rem)] overflow-y-auto p-3"
    >
      <WorkspaceDetails threadId={threadId} workspace={workspace} isReadOnly={isReadOnly === true} refusal={shownRefusal} onRename={rename} />
      {workspace.full_run && <FullRunDetails fullRun={workspace.full_run} onFixTaskOpened={popover.close} />}
      {(!isEnded || offeredActions(workspace).length > 0) && <div className="mt-3 flex items-center gap-1 border-t border-divider pt-2">
        {!isEnded && <button type="button" onClick={showDiff} aria-keyshortcuts={DIFF_KEY} title={`Diff (${DIFF_KEY})`} className={ACTION_BUTTON_CLASS}>Diff</button>}
        {offeredActions(workspace).map((action) => (
          <button key={action} type="button" onClick={() => run(action)} disabled={pendingAction !== null} aria-keyshortcuts={ACTION_KEYS[action]} title={`${ACTION_LABELS[action]} (${ACTION_KEYS[action]})`} className={ACTION_BUTTON_CLASS}>
            {ACTION_LABELS[action]}
          </button>
        ))}
      </div>}
    </PillPopover>
    {isReadOnly && <span className="whitespace-nowrap pr-2 text-xs text-ink-muted">Read-only</span>}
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
      {workspace.has_uncommitted_changes && <p>Uncommitted changes in the worktree</p>}
      {!workspace.has_uncommitted_changes && workspace.has_unmerged_work && <p>{workspace.state === "landed" ? `Holds work that is not merged into ${workspace.target}` : `Committed, not yet merged into ${workspace.target}`}</p>}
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
