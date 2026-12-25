// The workspace's folder diff: ./DiffSurface over a folder's polled changes, with Neovim editing and the review footer.
// - The review goes to the caller's `review` target (with an optional choice among receivers) or, without one, to the clipboard
// - `root` is fixed per mount: callers key the viewer by it
"use client"

import { useState } from "react"
import { StyledSelect } from "@/components/ui/StyledSelect"
import { ErrorText } from "@/components/ui/ErrorText"
import type { RootDiffFiles } from "@/lib/domain/files"
import { cn } from "@/lib/utils"
import { useNeovimSetting } from "@/contexts/SettingsContext"
import { NeovimEditor } from "@/features/editor/NeovimEditor"
import { DiffSurface, FOCUS_RING } from "./DiffSurface"
import { useDiffNeovim } from "./useDiffNeovim"
import { useReviewSession, type ReviewTarget } from "./useReviewSession"
import { useRootDiff } from "./useRootDiff"

/** Stable for a directory without a file list, so the memoized tree skips renders. */
const NO_FILES: RootDiffFiles["files"] = []

function unavailableReason(changes: RootDiffFiles | null | undefined): string | undefined {
  if (changes === null) return "Could not read this directory"
  if (changes && !changes.is_git_repository) return "This file mount is not a git repository"
  return undefined
}

/** Show working-tree changes with optional line notes and batched review delivery. `root` is fixed per mount: key the viewer by it. */
export function DiffViewer({ root, review }: { root: string; review?: ReviewTarget }) {
  const neovim = useNeovimSetting()
  const [revision, setRevision] = useState(0)
  const { changes, patches } = useRootDiff(root, revision)
  const files = changes === undefined ? undefined : changes?.files ?? NO_FILES
  const { editing, openingPath, editError, clearEditError, editFile, session } = useDiffNeovim(root, () => setRevision((value) => value + 1))
  const { notes, notesByPath, draft, setDraft, actions, send, sending, sendError, copied } = useReviewSession(root, review, files ?? NO_FILES, patches)

  const footer = notes.length > 0 && <div aria-label="Review" className="border-t border-divider/50 px-3 py-2.5">
    {review?.choice && <div className="mb-2"><StyledSelect
      quiet
      ariaLabel="Send review to"
      value={review.choice.chosen}
      onChange={review.choice.choose}
      options={review.choice.options.map((option) => ({ value: option.id, label: option.label }))}
    /></div>}
    <div className="flex items-center gap-2 text-xs text-ink-muted">
      <span className="flex-1 tabular-nums">{notes.length} {notes.length === 1 ? "note" : "notes"}</span>
      <button
        type="button"
        disabled={(review && !review.canSend) || sending}
        onClick={() => void send()}
        className={cn("rounded-full bg-ink px-3 py-1.5 text-xs font-medium text-paper transition-opacity hover:opacity-90 focus-visible:outline-offset-2 disabled:opacity-40", FOCUS_RING)}
      >{sending ? "Exporting…" : review ? "Send review" : "Copy review"}</button>
    </div>
    {review && !review.canSend && <p className="mt-1.5 text-[11px] text-ink-faint">Sendable once the agent waits for you</p>}
    {!review && copied && <p role="status" className="mt-1.5 text-[11px] text-ink-faint">Review copied</p>}
    <ErrorText className="mt-1.5">{sendError}</ErrorText>
  </div>

  return <DiffSurface
    files={files}
    root={root}
    review={{ notesByPath, draft, setDraft, actions, patches }}
    unavailable={unavailableReason(changes)}
    editing={{
      isEditable: (file) => neovim.enabled && file.status !== "deleted",
      editFile,
      openingPath,
      editedPath: editing ? editing.path.slice(root.length + 1) : null,
      editor: <NeovimEditor terminal={session.terminal} status={session.status} onRestart={session.restart} className="h-full" />,
      error: editError,
      clearError: clearEditError,
    }}
    footer={footer}
  />
}
