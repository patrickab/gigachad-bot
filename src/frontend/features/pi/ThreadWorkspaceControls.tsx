// A thread's workspace in the Pi tab's top bar (contract thread-workspaces): its state at a glance, the details in a popover,
// and the actions Review and Merge (the factory's "land").
// - Reads the thread's shared workspace state (`useThreadWorkspaceState`, one poll per thread); renders nothing without a workspace
// - Offers only what the factory accepts: Review while `open`, Merge while `open` or `conflict`, nothing while a review or landing
//   runs or once the workspace ended (`landed`, `released`)
// - An action's answer is the whole state, `set` on the shared resource so every reader sees it at once; a refusal (the route's
//   `detail.message`) opens the details and shows until the workspace's state changes
// - Rendered by the bar (`app/_components/WorkspaceSurface.tsx`), handed there by ./useThreadWorkspace
"use client"

import { GitBranch } from "lucide-react"
import { useState } from "react"
import { PillPopover, usePillPopover } from "@/components/ui/PillPopover"
import { StatusDot, type StatusTone } from "@/components/ui/StatusDot"
import { TopBarExtra, useTopBarFit } from "@/components/ui/TopBarFit"
import { useThreadWorkspaceState } from "@/features/threads/threadWorkspace"
import { landThreadWorkspace, reviewThreadWorkspace, threadWorkspaceResource } from "@/lib/client"
import type { ThreadWorkspace, ThreadWorkspaceState } from "@/lib/domain/threads"

type WorkspaceAction = "review" | "merge"

const ACTION_REQUESTS: Record<WorkspaceAction, (threadId: string) => Promise<ThreadWorkspaceState>> = {
  review: reviewThreadWorkspace,
  merge: landThreadWorkspace,
}

const ACTION_LABELS: Record<WorkspaceAction, string> = { review: "Review", merge: "Merge" }

/** Why a landing failed, by the factory's `last_land.reason`. */
const LANDING_FAILURES: Record<string, string> = {
  conflict: "conflicts with the target",
  gates: "the gates failed",
  empty: "nothing to merge",
  moved: "the target moved",
  failed: "the landing failed",
}

const SHORT_COMMIT_LENGTH = 7

interface WorkspaceStatus {
  label: string
  tone: StatusTone
}

/** A refused action, shown while the workspace is still in the state it was refused in. */
interface Refusal {
  action: WorkspaceAction
  message: string
  state: ThreadWorkspace["state"]
}

/** The one thing the owner must know first, as the bar's short label. */
function workspaceStatus(workspace: ThreadWorkspace): WorkspaceStatus {
  switch (workspace.state) {
    case "landed": return { label: "merged", tone: "done" }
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
  if (workspace.state === "open") return ["review", "merge"]
  if (workspace.state === "conflict") return ["merge"]
  return []
}

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

/** The thread's workspace state and actions; nothing while it has no workspace or before its first read. */
export function ThreadWorkspaceControls({ threadId }: { threadId: string }) {
  const { state } = useThreadWorkspaceState(threadId)
  const popover = usePillPopover()
  const isCompact = useTopBarFit()?.right ?? false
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
    } catch (error) {
      setRefusal({ action, message: messageOf(error), state: workspace.state })
      popover.show()
    } finally {
      setPendingAction(null)
    }
  }

  return (
    <div className="flex min-w-0 items-center gap-0.5 pr-1">
      <PillPopover
        popover={popover}
        triggerLabel={`Workspace ${workspace.branch}: ${status.label}`}
        triggerContent={<>
          <StatusDot tone={status.tone} />
          <TopBarExtra collapsed={isCompact}><span className="inline-flex items-center gap-1"><GitBranch aria-hidden className="h-3.5 w-3.5" />{workspace.branch}</span></TopBarExtra>
          <span className="whitespace-nowrap">{status.label}</span>
        </>}
        label="Workspace"
        placement="below"
        align="end"
        portal="trigger"
        panelClassName="w-80 max-h-[min(70vh,32rem)] overflow-y-auto p-3"
      >
        <WorkspaceDetails workspace={workspace} refusal={shownRefusal} />
      </PillPopover>
      {offeredActions(workspace).map((action) => (
        <button
          key={action}
          type="button"
          onClick={() => run(action)}
          disabled={pendingAction !== null}
          className="h-7 whitespace-nowrap rounded-full px-2.5 text-xs text-ink-muted transition-colors hover:bg-hover hover:text-ink focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-divider-strong disabled:pointer-events-none disabled:opacity-40"
        >
          {ACTION_LABELS[action]}
        </button>
      ))}
    </div>
  )
}

/** Everything the owner may need: branch and target, how far behind, the conflict, the review, the last landing, a refusal. */
function WorkspaceDetails({ workspace, refusal }: { workspace: ThreadWorkspace; refusal: Refusal | null }) {
  const { conflict, review, last_land: lastLanding } = workspace
  const isEnded = workspace.state === "landed" || workspace.state === "released"
  return (
    <div className="space-y-2.5 text-xs text-ink-muted">
      <p className="break-all text-ink">{workspace.branch} → {workspace.target}</p>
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
      {review?.state === "running" && <p>Review running…</p>}
      {review?.state === "done" && <div>
        <p className="text-ink">Review: {review.verdict === "approve" ? "approved" : "changes requested"}</p>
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
