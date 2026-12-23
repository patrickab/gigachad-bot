// A thread's workspace in the Pi tab's composer row, after the repo label (contract thread-workspaces): a branch icon whose popover
// holds the workspace's state, details and the actions Diff, Review, Merge (the factory's "land") and Fix findings.
// - Reads the thread's shared workspace state (`useThreadWorkspaceState`, one poll per thread); renders nothing without a workspace
// - Diff (`onDiff`) shows the workspace's changes in the file panel (./useThreadWorkspace) until the workspace ended
// - Offers only what the factory accepts: Review while `open`, Merge while `open` or `conflict`, nothing while a review or landing
//   runs, while a follow-up is pending or once the workspace ended (`landed`, `released`)
// - A pending follow-up (`follow_up`, contract workspace-follow-ups: the backend goes on by itself) is named in the label and the
//   details, the fix of a failed merge with its attempt
// - Fix findings, while `open` with a finished review that has findings, sends them to the thread's agent (`onSend`) and closes
//   the popover, so a double click sends once
// - A double-click on the branch name renames the branch (Enter or leaving the field saves, Escape cancels) while the workspace is
//   `open` or `conflict`: the factory refuses a taken or invalid name
// - The icon turns red on a conflict, a failed merge or a failed full run after the merge: the state the owner must act on, not while
//   the agent is fixing it
// - A failed full run names the factory's fix task, which opens in the floating agent window (./agentWindow); without a window host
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
import { landThreadWorkspace, renameThreadWorkspace, reviewThreadWorkspace, threadWorkspaceResource } from "@/lib/client"
import type { ThreadWorkspace, ThreadWorkspaceState } from "@/lib/domain/threads"
import { cn, describeError } from "@/lib/utils"
import { useAgentWindow } from "./agentWindow"

type WorkspaceAction = "review" | "merge"
type PopoverAction = WorkspaceAction | "fix"
type FullRun = NonNullable<ThreadWorkspace["full_run"]>

const ACTION_REQUESTS: Record<WorkspaceAction, (threadId: string) => Promise<ThreadWorkspaceState>> = {
  review: reviewThreadWorkspace,
  merge: landThreadWorkspace,
}

const ACTION_LABELS: Record<PopoverAction | "rename", string> = { review: "Review", merge: "Merge", fix: "Fix findings", rename: "Rename" }

/** Why a landing failed, by the factory's `last_land.reason`. */
const LANDING_FAILURES: Record<string, string> = {
  conflict: "conflicts with the target",
  gates: "the gates failed",
  empty: "nothing to merge",
  moved: "the target moved",
  failed: "the landing failed",
}

/** Fix turns the backend tries per Merge click (contract workspace-follow-ups). */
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
  action: PopoverAction | "rename"
  message: string
  state: ThreadWorkspace["state"]
}

/** The one thing the owner must know first, as the bar's short label. */
function workspaceStatus(workspace: ThreadWorkspace): WorkspaceStatus {
  if (workspace.follow_up) return { label: workspace.follow_up.kind === "brief" ? "writing brief" : "fixing merge", tone: "active" }
  switch (workspace.state) {
    case "landed": return workspace.full_run ? FULL_RUN_STATUS[workspace.full_run.state] : { label: "merged", tone: "done" }
    case "released": return { label: "released", tone: "idle" }
    case "landing": return { label: "merging", tone: "active" }
    case "reviewing": return { label: "reviewing", tone: "active" }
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
function offeredActions(workspace: ThreadWorkspace): WorkspaceAction[] {
  if (workspace.follow_up) return []
  if (workspace.state === "open") return ["review", "merge"]
  if (workspace.state === "conflict") return ["merge"]
  return []
}

/** The review findings the agent can be asked to fix: those of a finished review while the workspace is open. */
function fixableFindings(workspace: ThreadWorkspace): string[] {
  if (workspace.follow_up || workspace.state !== "open" || workspace.review?.state !== "done") return []
  return workspace.review.findings
}

function fixRequest(findings: string[]): string {
  return `Fix these review findings:\n\n${findings.map((finding) => `- ${finding}`).join("\n")}`
}

interface ThreadWorkspaceControlsProps {
  threadId: string
  /** Show the workspace's changes. */
  onDiff: () => void
  /** Send a message to the thread's agent. */
  onSend: (text: string) => Promise<void>
}

/** The thread's workspace state and actions; nothing while it has no workspace or before its first read. */
export function ThreadWorkspaceControls({ threadId, onDiff, onSend }: ThreadWorkspaceControlsProps) {
  const { state } = useThreadWorkspaceState(threadId)
  const popover = usePillPopover()
  const [pendingAction, setPendingAction] = useState<PopoverAction | null>(null)
  const [refusal, setRefusal] = useState<Refusal | null>(null)
  const workspace = state?.workspace
  if (!workspace) return null

  const status = workspaceStatus(workspace)
  const shownRefusal = refusal?.state === workspace.state ? refusal : null
  const findings = fixableFindings(workspace)
  const perform = async (action: PopoverAction, request: () => Promise<void>) => {
    setPendingAction(action)
    setRefusal(null)
    try {
      await request()
    } catch (error) {
      setRefusal({ action, message: describeError(error), state: workspace.state })
      popover.show()
    } finally {
      setPendingAction(null)
    }
  }

  const run = (action: WorkspaceAction) => perform(action, async () => {
    threadWorkspaceResource(threadId).set(await ACTION_REQUESTS[action](threadId))
  })
  const fixFindings = () => perform("fix", async () => {
    await onSend(fixRequest(findings))
    popover.close()
  })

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
  return (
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
      <WorkspaceDetails workspace={workspace} refusal={shownRefusal} onRename={rename} />
      {workspace.full_run && <FullRunDetails fullRun={workspace.full_run} onFixTaskOpened={popover.close} />}
      {(!isEnded || offeredActions(workspace).length > 0) && <div className="mt-3 flex items-center gap-1 border-t border-divider pt-2">
        {!isEnded && <button type="button" onClick={showDiff} className={ACTION_BUTTON_CLASS}>Diff</button>}
        {offeredActions(workspace).map((action) => (
          <button key={action} type="button" onClick={() => run(action)} disabled={pendingAction !== null} className={ACTION_BUTTON_CLASS}>
            {ACTION_LABELS[action]}
          </button>
        ))}
        {findings.length > 0 && <button type="button" onClick={fixFindings} disabled={pendingAction !== null} className={ACTION_BUTTON_CLASS}>
          {ACTION_LABELS.fix}
        </button>}
      </div>}
    </PillPopover>
  )
}

/** Everything the owner may need: branch and target, how far behind, the conflict, the review, the last landing, a refusal. */
function WorkspaceDetails({ workspace, refusal, onRename }: { workspace: ThreadWorkspace; refusal: Refusal | null; onRename: (branch: string) => void }) {
  const { conflict, review, follow_up: followUp, last_land: lastLanding } = workspace
  const isEnded = workspace.state === "landed" || workspace.state === "released"
  const isRenamable = workspace.state === "open" || workspace.state === "conflict"
  return (
    <div className="space-y-2.5 text-xs text-ink-muted">
      <p className="break-all text-ink">
        {isRenamable ? <BranchName branch={workspace.branch} onRename={onRename} /> : workspace.branch} → {workspace.target}
      </p>
      {refusal && <p role="alert" className="text-danger">{ACTION_LABELS[refusal.action]} refused: {refusal.message}</p>}
      {workspace.state === "released" && <p>The workspace was released.</p>}
      {workspace.state === "landing" && <p>Merging into {workspace.target}…</p>}
      {!isEnded && workspace.behind > 0 && <p>{workspace.behind} commits behind {workspace.target}</p>}
      {conflict && <div>
        <p>Conflicts with {conflict.target} in:</p>
        <ul className="mt-1 space-y-0.5 font-mono text-ink">
          {conflict.files.map((file) => <li key={file} className="break-all">{file}</li>)}
        </ul>
      </div>}
      {followUp?.kind === "brief" && <p>The agent is writing the brief; the review starts by itself.</p>}
      {followUp?.kind === "fix" && <p>The agent is fixing the failed merge (attempt {followUp.attempt} of {MAX_FIX_ATTEMPTS}); the merge is tried again by itself.</p>}
      {review?.state === "running" && <p>Review running…</p>}
      {review?.state === "done" && <div>
        <p className="text-ink">Review: {review.verdict === "approve" ? "approved" : "changes requested"}</p>
        {!review.has_brief && <p>Reviewed without the agent&apos;s brief.</p>}
        {review.findings.length > 0 && <ul className="mt-1 list-disc space-y-0.5 pl-4">
          {review.findings.map((finding, index) => <li key={index}>{finding}</li>)}
        </ul>}
      </div>}
      {lastLanding?.ok && lastLanding.commit && <p>Merged as <span className="font-mono text-ink">{lastLanding.commit.slice(0, SHORT_COMMIT_LENGTH)}</span></p>}
      {lastLanding && !lastLanding.ok && <div>
        <p className="text-danger">Merge failed: {LANDING_FAILURES[lastLanding.reason ?? ""] ?? lastLanding.reason}</p>
        {lastLanding.detail && <pre className="mt-1 max-h-40 overflow-auto whitespace-pre-wrap break-words rounded-md bg-surface-elevated p-2 font-mono text-[11px] text-ink">{lastLanding.detail}</pre>}
      </div>}
    </div>
  )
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
