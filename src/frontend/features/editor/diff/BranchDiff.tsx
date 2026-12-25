// A branch's diff (a factory task's, a thread workspace's): its changed files in a sidebar card beside per-file diff sections with
// review comments. Takes files parsed by ./branchPatch and a review session; built from ./FileSection, ./ReviewAnnotations, ./diffTree.
"use client"

import { useRef } from "react"
import { useColumnWidth } from "@/components/ui/columnResize"
import { SelectionBubble } from "@/components/ui/SelectionBubble"
import { SIDEBAR_CARD_CLASS } from "@/components/ui/SidePanel"
import type { BranchDiffFile } from "./branchPatch"
import { selectedComment } from "./diffSelection"
import { ChangedFiles, ChangeSummary } from "./diffTree"
import { FileSection } from "./FileSection"
import type { ReviewNote } from "./review"
import { Annotations } from "./ReviewAnnotations"
import { LAYOUTS, useDiffLayout } from "./useDiffLayout"
import { useDiffScroll } from "./useDiffScroll"
import { NO_NOTES, type Draft, type ReviewActions } from "./useReviewSession"
import type { FilePatch } from "./useRootDiff"
import { useSelectionAction } from "@/hooks/useSelectionAction"
import { cn } from "@/lib/utils"

const FOCUS_RING = "focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"

/** Stable while the first read runs, so the memoized tree skips renders. */
const NO_FILES: BranchDiffFile[] = []

/** A branch's files are not edited from its diff. */
const noEdit = () => {}

/** The pending review comments, the open draft and what edits them, from a review session (e.g. `useTaskReview`). */
export interface BranchDiffReview {
  notesByPath: Map<string, ReviewNote[]>
  draft: Draft | null
  setDraft: (draft: Draft) => void
  actions: ReviewActions
  patches: Record<string, FilePatch>
}

function Placeholder({ children }: { children: string }) {
  return <div className="flex h-full items-center justify-center px-4 text-center text-xs text-ink-faint">{children}</div>
}

/**
 * A branch's changes as the editor's diff view shows a checkout's: the changed files as a tree, one section per file,
 * unified or split, laid out like `DiffViewer`. `files` come parsed by `parseBranchDiff` (undefined while the first read runs).
 *
 * - `root` names the branch in the tree's label
 * - Selected code offers a comment on its line; comments show under their line, those whose line or file left the diff
 *   above their file or under the tree
 */
export function BranchDiff({ files, root, review }: { files: BranchDiffFile[] | undefined; root: string; review: BranchDiffReview }) {
  const scrollContainer = useRef<HTMLDivElement>(null)
  const shown = files ?? NO_FILES
  const { selected, registerSection, jumpToFile, trackScroll } = useDiffScroll(scrollContainer, shown, false)
  const { layout, choose: chooseLayout, split } = useDiffLayout(scrollContainer)
  const { width: columnWidth, startResize } = useColumnWidth()
  const { notesByPath, draft, setDraft, actions, patches } = review
  const { selected: selectionAction, clear: clearSelectionAction } = useSelectionAction(scrollContainer, (container) => selectedComment(container, patches), { live: true })

  const activePath = shown.some((file) => file.path === selected) ? selected : shown[0]?.path ?? null

  return <div className="flex h-full">
    <nav aria-label="Changed files" className={cn("mb-3 ml-3 flex w-72 shrink-0 flex-col border border-divider/50", SIDEBAR_CARD_CLASS)}>
      <div className="min-h-0 flex-1 overflow-y-auto px-2 py-3">
        {shown.length > 0 && <ChangeSummary files={shown} />}
        <ChangedFiles files={shown} activePath={activePath} onSelect={jumpToFile} root={root} notesByPath={notesByPath} />
        {files && [...notesByPath].filter(([path]) => !files.some((file) => file.path === path)).map(([path, missingNotes]) => <div key={path} className="mt-3">
          <p className="truncate px-1 text-xs text-ink-faint">{path} · no longer in diff</p>
          <Annotations notes={missingNotes} draft={draft} showNewDraft={false} outdated actions={actions} className="pl-1" />
        </div>)}
      </div>
    </nav>
    <div className="flex min-w-0 flex-1 flex-col">
      <div className="flex h-7 shrink-0 items-center gap-3 px-3 text-[10px] text-ink-faint">
        <span className="min-w-0 flex-1 truncate">{activePath ?? ""}</span>
        <div role="group" aria-label="Diff layout" className="flex shrink-0 gap-0.5">
          {LAYOUTS.map((option) => <button
            key={option}
            type="button"
            aria-pressed={layout === option}
            onClick={() => chooseLayout(option)}
            className={cn("rounded px-1.5 py-0.5 capitalize", FOCUS_RING, layout === option ? "text-ink" : "hover:text-ink")}
          >{option}</button>)}
        </div>
      </div>
      <div
        ref={scrollContainer}
        role="region"
        aria-label="Diff"
        tabIndex={0}
        onScroll={trackScroll}
        className="@container min-h-0 flex-1 overflow-y-auto px-3 pb-3 focus-visible:outline focus-visible:outline-1 focus-visible:-outline-offset-1 focus-visible:outline-ink-muted/40"
      >
        {!files ? <Placeholder>Loading changes</Placeholder>
          : files.length === 0 ? <Placeholder>No changes</Placeholder>
          : <div data-chat-column className="mx-auto flex w-full flex-col gap-4" style={{ maxWidth: columnWidth }}>
            {files.map((file) => <FileSection
              key={file.path} path={file.path} added={file.added} removed={file.removed} patch={file.patch} isTooLarge={file.isTooLarge}
              editable={false} opening={false} openingThis={false} onEdit={noEdit} register={registerSection}
              split={split} notes={notesByPath.get(file.path) ?? NO_NOTES} draft={draft?.anchor.path === file.path ? draft : null}
              actions={actions} onResizeStart={startResize}
            />)}
          </div>}
      </div>
      {selectionAction && <SelectionBubble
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
