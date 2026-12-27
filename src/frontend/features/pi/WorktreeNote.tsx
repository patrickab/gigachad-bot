// The note in the composer row of a session that works in the main checkout because its repository gives no worktrees: why, and the
// setup form. Nothing for a session with a workspace, outside git, or where the place itself asks for no worktree.
"use client"

import { FolderGit2 } from "lucide-react"
import { useState } from "react"
import { useThreadWorkspaceState } from "@/features/threads/threadWorkspace"
import { useLoaded } from "@/hooks/useLoaded"
import { fetchThreadBranches } from "@/lib/client"
import { FactorySetupDialog } from "@/features/factory/panel/setup/FactorySetupDialog"

const REASONS = {
  unconfigured: "This session works in the main checkout: the repository has no committed factory.yaml. Click to set it up.",
  off: "This session works in the main checkout: worktrees are turned off in factory.yaml. Click to change it.",
}

export function WorktreeNote({ threadId, cwd }: { threadId: string; cwd: string | null }) {
  const { state } = useThreadWorkspaceState(threadId)
  const hasNoWorkspace = state !== null && state !== undefined && !state.workspace
  const { value: branches } = useLoaded(hasNoWorkspace ? cwd : null, fetchThreadBranches)
  const [isOpen, setOpen] = useState(false)
  const [isSaved, setSaved] = useState(false)
  const reason = branches?.no_worktree
  if (!hasNoWorkspace || !cwd || !reason) return null
  const title = isSaved ? "Saved. Sessions you start from now on follow the new settings." : REASONS[reason]
  return (
    <>
      <button type="button" title={title} onClick={() => setOpen(true)}
        className="flex h-7 shrink-0 items-center gap-1.5 rounded-full px-2 text-[13px] text-ink-subtle transition-colors hover:bg-hover hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted">
        <FolderGit2 aria-hidden className="h-3.5 w-3.5 shrink-0" />{isSaved ? "Worktrees from the next session" : "No worktree"}
      </button>
      <FactorySetupDialog repo={cwd} open={isOpen} onClose={() => setOpen(false)} onSaved={() => { setSaved(true); setOpen(false) }} />
    </>
  )
}
