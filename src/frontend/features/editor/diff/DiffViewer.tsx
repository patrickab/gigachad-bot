// The diff of a folder's uncommitted changes, live, with Neovim editing and review comments.
"use client"

import { useEffect, useEffectEvent, useState } from "react"
import { ErrorText } from "@/components/ui/ErrorText"
import type { RootDiffFiles } from "@/lib/domain/files"
import { useNeovimSetting } from "@/contexts/SettingsContext"
import { NeovimEditor } from "@/features/editor/NeovimEditor"
import { baseName } from "@/lib/paths"
import { DiffSurface } from "./DiffSurface"
import { ReviewButton } from "./ReviewAnnotations"
import { useDiffNeovim, useEditedDiffFile, type DiffNeovimOptions } from "./useDiffNeovim"
import { useReviewNotes } from "./review"
import { useReviewSession, type ReviewTarget } from "./useReviewSession"
import { useRootDiff } from "./useRootDiff"

const NO_FILES: RootDiffFiles["files"] = []

function unavailableReason(changes: RootDiffFiles | null | undefined): string | undefined {
  if (changes === null) return "Could not read this directory"
  if (changes && !changes.is_git_repository) return "This file mount is not a git repository"
  return undefined
}

function DiffNeovimEditor(props: DiffNeovimOptions) {
  const { terminal, status, restart } = useDiffNeovim(props)
  return <NeovimEditor terminal={terminal} status={status} onRestart={restart} className="h-full" />
}

/**
 * The review goes to `reviewer`, without one to the clipboard. `root` must stay the same for one mount: key the viewer by it.
 *
 * - `id` names this diff where several show one `root`: its pending comments are kept and its edited file is saved (`saveOpenDocument`) under it
 * - `onEditingChange` tells whether a file is open in Neovim, whose unsaved text an unmount drops
 *
 * `onClose` and `isShown` as in `DiffSurface`.
 */
export function DiffViewer({ root, id = root, reviewer, onEditingChange, onClose, isShown = true }: {
  root: string
  id?: string
  reviewer?: ReviewTarget
  onEditingChange?: (isEditing: boolean) => void
  onClose: () => void
  isShown?: boolean
}) {
  const neovim = useNeovimSetting()
  const [revision, setRevision] = useState(0)
  const { changes, patches } = useRootDiff(root, revision, isShown)
  const files = changes?.files
  const { edited, editedPath, openingPath, editError, setEditError, clearEditError, editFile, stopEditing } = useEditedDiffFile(root)
  const isEditing = edited !== null
  const returnToDiff = () => {
    stopEditing()
    setRevision((value) => value + 1)
  }
  const reportEditing = useEffectEvent((value: boolean) => onEditingChange?.(value))
  useEffect(() => reportEditing(isEditing), [isEditing])
  const { notes, notesByPath, draft, setDraft, actions, send, sending, sendError, copied } = useReviewSession(useReviewNotes(id), reviewer, files ?? NO_FILES, patches)

  return <DiffSurface
    files={files}
    root={root}
    review={{ notesByPath, draft, setDraft, actions, patches }}
    unavailable={unavailableReason(changes)}
    onClose={onClose}
    isShown={isShown}
    heading={`Uncommitted changes · ${baseName(root)}`}
    headerAction={<>
      <ErrorText>{sendError}</ErrorText>
      {copied && <span role="status">Review copied</span>}
      <ReviewButton label={reviewer ? "Send review" : "Copy review"} count={notes.length} isBusy={sending} onClick={() => void send()} />
    </>}
    editing={{
      isEditable: (file) => neovim.enabled && file.status !== "deleted",
      editFile,
      openingPath,
      editedPath,
      editor: edited && <DiffNeovimEditor file={edited} saveId={id} onSaveError={setEditError} onQuit={returnToDiff} />,
      error: editError,
      clearError: clearEditError,
    }}
  />
}
