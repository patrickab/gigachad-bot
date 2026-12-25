// The diff view itself: the changed files in a sidebar card beside per-file diff sections with review comments.
// - ./DiffViewer (a folder) and ./BranchDiff (a branch) feed it files and a review; only the folder diff adds editing and a footer
// - Undefined `files` means no file list was read: pending notes are then not reported as "no longer in diff"
// - `files` keeps its identity while unchanged, the memoized tree relies on it
// - The left and right arrow keys jump between notes, except in an open comment field
// - Built from ./FileSection, ./ReviewAnnotations, ./diffTree and the scroll and layout hooks beside it
"use client"

import { useCallback, useRef, type ReactNode } from "react"
import { useColumnWidth } from "@/components/ui/columnResize"
import { ErrorText } from "@/components/ui/ErrorText"
import { SelectionBubble } from "@/components/ui/SelectionBubble"
import { SIDEBAR_CARD_CLASS } from "@/components/ui/SidePanel"
import { ViewSwitch } from "@/components/ui/ViewSwitch"
import { useSelectionAction } from "@/hooks/useSelectionAction"
import type { RootDiffFiles } from "@/lib/domain/files"
import { cn, isModKey } from "@/lib/utils"
import { selectedComment } from "./diffSelection"
import { ChangedFiles, ChangeSummary } from "./diffTree"
import { FileSection } from "./FileSection"
import type { ReviewNote } from "./review"
import { Annotations } from "./ReviewAnnotations"
import { LAYOUTS, useDiffLayout } from "./useDiffLayout"
import { jumpToNote, useDiffScroll } from "./useDiffScroll"
import { NO_NOTES, type Draft, type ReviewActions } from "./useReviewSession"
import type { FilePatch } from "./useRootDiff"

export const FOCUS_RING = "focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"

export type DiffSurfaceFile = RootDiffFiles["files"][number] & { isTooLarge?: boolean }

/** Stable while the first read runs, so the memoized tree skips renders. */
const NO_FILES: DiffSurfaceFile[] = []

const noEdit = () => {}

/** The pending review comments, the open draft, what edits them, and the patches they are anchored in. */
export interface DiffReview {
  notesByPath: Map<string, ReviewNote[]>
  draft: Draft | null
  setDraft: (draft: Draft) => void
  actions: ReviewActions
  patches: Record<string, FilePatch>
}

/** Editing files from the diff; while a file opens or is edited, file selection is blocked. */
export interface DiffEditing {
  isEditable: (file: DiffSurfaceFile) => boolean
  editFile: (path: string) => void
  openingPath: string | null
  editedPath: string | null
  /** Shown instead of the diff while `editedPath` is set. */
  editor: ReactNode
  error: string
  clearError: () => void
}

function Placeholder({ children }: { children: string }) {
  return <div className="flex h-full items-center justify-center px-4 text-center text-xs text-ink-faint">{children}</div>
}

/**
 * Changed files as a tree and one section per file, unified or split.
 *
 * - `files` is undefined until a listing was read; `unavailable` says why there is no diff to read
 * - `root` names the folder or branch in the tree's label
 * - Selected code offers a comment on its line; comments show under their line, those whose line or file left the diff
 *   above their file or under the tree
 */
export function DiffSurface({ files, root, review, unavailable, editing, footer }: {
  files: DiffSurfaceFile[] | undefined
  root: string
  review: DiffReview
  unavailable?: string
  editing?: DiffEditing
  footer?: ReactNode
}) {
  const scrollContainer = useRef<HTMLDivElement>(null)
  const shown = files ?? NO_FILES
  const editedPath = editing?.editedPath ?? null
  const isEditing = editedPath !== null
  const isOpening = !!editing && editing.openingPath !== null
  const isBlocked = isEditing || isOpening
  const { selected, registerSection, jumpToFile, trackScroll } = useDiffScroll(scrollContainer, shown, isBlocked)
  const { layout, choose: chooseLayout, split } = useDiffLayout(scrollContainer)
  const { width: columnWidth, startResize } = useColumnWidth()
  const { notesByPath, draft, setDraft, actions, patches } = review
  const { selected: selectionAction, clear: clearSelectionAction } = useSelectionAction(scrollContainer, (container) => selectedComment(container, patches), { live: true })

  const activePath = editedPath ?? (shown.some((file) => file.path === selected) ? selected : shown[0]?.path ?? null)
  const clearEditError = editing?.clearError
  const selectFile = useCallback((path: string) => {
    if (isBlocked) return
    clearEditError?.()
    jumpToFile(path)
  }, [isBlocked, clearEditError, jumpToFile])

  const placeholder = unavailable ?? (!files ? "Loading changes" : files.length === 0 ? "No changes" : null)

  return <div className="flex h-full">
    <nav aria-label="Changed files" className={cn("mb-3 ml-3 flex w-72 shrink-0 flex-col border border-divider/50", SIDEBAR_CARD_CLASS)}>
      <div className="min-h-0 flex-1 overflow-y-auto px-2 py-3">
        {shown.length > 0 && <ChangeSummary files={shown} />}
        <ChangedFiles files={shown} activePath={activePath} onSelect={selectFile} root={root} notesByPath={notesByPath} />
        {files && [...notesByPath].filter(([path]) => !files.some((file) => file.path === path)).map(([path, missingNotes]) => <div key={path} className="mt-3">
          <p className="truncate px-1 text-xs text-ink-faint">{path} · no longer in diff</p>
          <Annotations notes={missingNotes} draft={draft} showNewDraft={false} outdated actions={actions} className="pl-1" />
        </div>)}
      </div>
      {footer}
    </nav>
    <div className="flex min-w-0 flex-1 flex-col">
      <div className="flex h-7 shrink-0 items-center gap-3 px-3 text-[10px] text-ink-faint">
        <span className="min-w-0 flex-1 truncate">{activePath ?? ""}</span>
        {isEditing ? <span>HEAD · working file · :w saves · :qa returns</span> : <ViewSwitch label="Diff layout" value={layout} onChange={chooseLayout} options={LAYOUTS.map((option) => [option, option] as const)} className="flex shrink-0 gap-0.5" buttonClass={cn("rounded px-1.5 py-0.5 capitalize", FOCUS_RING)} activeClass="text-ink" inactiveClass="hover:text-ink" />}
      </div>
      <ErrorText className="px-3 py-1">{editing?.error}</ErrorText>
      {isEditing && <div className="min-h-0 flex-1 overflow-hidden">{editing?.editor}</div>}
      <div
        ref={scrollContainer}
        role="region"
        aria-label="Diff"
        tabIndex={0}
        onScroll={trackScroll}
        onKeyDown={(event) => {
          const arrow = event.key === "ArrowRight" ? 1 : event.key === "ArrowLeft" ? -1 : 0
          if (!arrow || notesByPath.size === 0 || event.target instanceof HTMLTextAreaElement || event.altKey || isModKey(event) || event.shiftKey) return
          event.preventDefault()
          jumpToNote(event.currentTarget, arrow)
        }}
        className={cn("@container min-h-0 flex-1 overflow-y-auto px-3 pb-3 focus-visible:outline focus-visible:outline-1 focus-visible:-outline-offset-1 focus-visible:outline-ink-muted/40", isEditing && "hidden")}
      >
        {placeholder !== null ? <Placeholder>{placeholder}</Placeholder>
          : <div data-chat-column className="mx-auto flex w-full flex-col gap-4" style={{ maxWidth: columnWidth }}>
            {shown.map((file) => <FileSection
              key={file.path} path={file.path} added={file.added} removed={file.removed} patch={patches[file.path]} isTooLarge={file.isTooLarge}
              editable={!!editing && editing.isEditable(file)} opening={isOpening} openingThis={editing?.openingPath === file.path}
              onEdit={editing?.editFile ?? noEdit} register={registerSection}
              split={split} notes={notesByPath.get(file.path) ?? NO_NOTES} draft={draft?.anchor.path === file.path ? draft : null}
              actions={actions} onResizeStart={startResize}
            />)}
          </div>}
      </div>
      {selectionAction && !isEditing && <SelectionBubble
        bounds={selectionAction.bounds}
        label="Add comment to selection"
        onActivate={() => {
          setDraft({ anchor: selectionAction.anchor, noteId: null, comment: "" })
          clearSelectionAction()
          window.getSelection()?.removeAllRanges()
        }}
      />}
    </div>
  </div>
}
