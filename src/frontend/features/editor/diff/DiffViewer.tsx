// The diff of a folder's uncommitted changes, live, with Neovim editing and review comments.
"use client"

import { useState } from "react"
import { PRIMARY_BUTTON_CLASS } from "@/components/ui/controlClasses"
import { ErrorText } from "@/components/ui/ErrorText"
import type { RootDiffFiles } from "@/lib/domain/files"
import { useNeovimSetting } from "@/contexts/SettingsContext"
import { NeovimEditor } from "@/features/editor/NeovimEditor"
import { DiffSurface } from "./DiffSurface"
import { useDiffNeovim } from "./useDiffNeovim"
import { useReviewNotes } from "./review"
import { useReviewSession } from "./useReviewSession"
import { useRootDiff } from "./useRootDiff"

const NO_FILES: RootDiffFiles["files"] = []

function unavailableReason(changes: RootDiffFiles | null | undefined): string | undefined {
  if (changes === null) return "Could not read this directory"
  if (changes && !changes.is_git_repository) return "This file mount is not a git repository"
  return undefined
}

/** The review is copied to the clipboard. `root` must stay the same for one mount: key the viewer by it. */
export function DiffViewer({ root }: { root: string }) {
  const neovim = useNeovimSetting()
  const [revision, setRevision] = useState(0)
  const { changes, patches } = useRootDiff(root, revision)
  const files = changes?.files
  const { editing, openingPath, editError, clearEditError, editFile, session } = useDiffNeovim(root, () => setRevision((value) => value + 1))
  const { notes, notesByPath, draft, setDraft, actions, send, sending, sendError, copied } = useReviewSession(useReviewNotes(root), undefined, files ?? NO_FILES, patches)

  const footer = notes.length > 0 && <div aria-label="Review" className="border-t border-divider/50 px-3 py-2.5">
    <div className="flex items-center gap-2 text-xs text-ink-muted">
      <span className="flex-1 tabular-nums">{notes.length} {notes.length === 1 ? "note" : "notes"}</span>
      <button
        type="button"
        disabled={sending}
        onClick={() => void send()}
        className={PRIMARY_BUTTON_CLASS}
      >{sending ? "Exporting…" : "Copy review"}</button>
    </div>
    {copied && <p role="status" className="mt-1.5 text-[11px] text-ink-faint">Review copied</p>}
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
