// The diff view itself: the changed files beside per-file diff sections with review comments.
// - While it shows, the files take over the app's sidebar (components/ui/SidebarTakeover); where there is none they lie in a card beside the diff
// - ./DiffViewer (a folder) and ./BranchDiff (a branch) feed it files and a review; only the folder diff adds editing and a footer
// - Undefined `files` means no file list was read: pending notes are then not reported as "no longer in diff"
// - `files` keeps its identity while unchanged, the memoized tree relies on it
// - The left and right arrow keys jump between notes, except in an open comment field
// - Built from ./FileSection, ./ReviewAnnotations, ./diffTree and the scroll and layout hooks beside it
"use client"

import { useCallback, useEffect, useRef, useState, type ReactNode } from "react"
import { ListTree } from "lucide-react"
import { PassageActions } from "@/components/content/passages/PassageActions"
import type { AskProps } from "@/components/content/passages/Passages"
import { wholeWords } from "@/components/content/passages/shownText"
import { useColumnWidth } from "@/components/ui/columnResize"
import { ErrorText } from "@/components/ui/ErrorText"
import { SIDEBAR_CARD_CLASS, SidePanelScroll } from "@/components/ui/SidePanel"
import { SidebarTakeoverContent, useSidebarTakeover } from "@/components/ui/SidebarTakeover"
import { ViewSwitch } from "@/components/ui/ViewSwitch"
import { useTabActive } from "@/contexts/TabContext"
import { useSelectionAction } from "@/hooks/useSelectionAction"
import type { DiffStart, RootDiffFiles } from "@/lib/domain/files"
import { cancelInteraction, interactionPainted, showSurface } from "@/lib/perf"
import { cn, isModKey } from "@/lib/utils"
import { selectedComment, type SelectedComment } from "./diffSelection"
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

/** The choice of what a branch's changes are compared with; the end is always its current state. */
export interface DiffStartChoice {
  value: DiffStart
  onChange: (start: DiffStart) => void
}

const DIFF_STARTS = [["target", "Target branch"], ["session", "Session start"]] as const

/** The pending review comments, the open draft, what edits them, and the patches they are anchored in. */
export interface DiffReview {
  notesByPath: Map<string, ReviewNote[]>
  draft: Draft | null
  setDraft: (draft: Draft) => void
  actions: ReviewActions
  patches: Record<string, FilePatch>
}

/** What the ask card gets for selected code; `path` names the file. */
function askedPassage({ anchor, bounds, lines }: SelectedComment): AskProps["passage"] {
  const text = anchor.selectedText ?? anchor.lineText
  const name = anchor.side === "old" ? `${anchor.path} before the change` : anchor.path
  return { document: { key: anchor.path, name, isReadable: anchor.side === "new" }, text, lines, bounds, anchor: { quote: text, before: "", after: "", at: 0, hash: "" } }
}

/** Tell the performance records that the diff is in front, and end `open_diff` once its first file shows. */
function useDiffRecords({ files, patches, unavailable, isInFront }: {
  files: DiffSurfaceFile[] | undefined
  patches: Record<string, FilePatch>
  unavailable: string | undefined
  isInFront: boolean
}) {
  const fileCount = files?.length
  const firstFile = files?.[0]
  const isFirstPatchRead = !firstFile || firstFile.isTooLarge || patches[firstFile.path] !== undefined
  const hasContent = files !== undefined && isFirstPatchRead

  useEffect(() => {
    if (isInFront && fileCount !== undefined) return showSurface("diff", fileCount)
  }, [isInFront, fileCount])
  useEffect(() => {
    if (unavailable) cancelInteraction("open_diff")
    else if (isInFront && hasContent) interactionPainted("open_diff", "shown", { count: fileCount })
  }, [unavailable, isInFront, hasContent, fileCount])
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
 * - Selected code offers a question (`renderAsk`) and a comment on its line; comments show under their line, those whose line or file left the diff
 *   above their file or under the tree
 */
export function DiffSurface({ files, root, review, unavailable, editing, footer, renderAsk, onClose, isShown = true, start }: {
  files: DiffSurfaceFile[] | undefined
  root: string
  review: DiffReview
  unavailable?: string
  editing?: DiffEditing
  footer?: ReactNode
  /** Answers a question about selected code, absent where nobody does. */
  renderAsk?: (props: AskProps) => ReactNode
  /** Closes the diff when the user shuts the sidebar on its changed files; without it only the files hide. Keep it stable. */
  onClose?: () => void
  /** False while its place in the tab hides it, e.g. behind another panel tab. */
  isShown?: boolean
  /** Absent where there is one start only. */
  start?: DiffStartChoice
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

  const isTabActive = useTabActive()
  const surface = useRef<HTMLDivElement>(null)
  const claim = useSidebarTakeover(surface, isTabActive, onClose)
  useDiffRecords({ files, patches, unavailable, isInFront: isTabActive && isShown })
  const [asked, setAsked] = useState<SelectedComment | null>(null)
  /** The selected code grown to whole words; the selection is given up for the card or note opened on it. */
  const takeSelection = (seen: SelectedComment): SelectedComment => {
    const selection = window.getSelection()
    if (selection && selection.rangeCount > 0) {
      const { startContainer, startOffset, endContainer, endOffset } = wholeWords(selection.getRangeAt(0))
      selection.setBaseAndExtent(startContainer, startOffset, endContainer, endOffset)
    }
    const taken = (scrollContainer.current && selectedComment(scrollContainer.current, patches)) ?? seen
    clearSelectionAction()
    selection?.removeAllRanges()
    return taken
  }

  const activePath = editedPath ?? (shown.some((file) => file.path === selected) ? selected : shown[0]?.path ?? null)
  const clearEditError = editing?.clearError
  const selectFile = useCallback((path: string) => {
    if (isBlocked) return
    clearEditError?.()
    jumpToFile(path)
  }, [isBlocked, clearEditError, jumpToFile])

  const placeholder = unavailable ?? (!files ? "Loading changes" : files.length === 0 ? "No changes" : null)

  const sidebar = <>
    <SidePanelScroll hasTopLine={claim !== null} className="px-2 py-3">
      {shown.length > 0 && <ChangeSummary files={shown} />}
      <ChangedFiles files={shown} activePath={activePath} onSelect={selectFile} root={root} notesByPath={notesByPath} hidesLabel={claim !== null} />
      {files && [...notesByPath].filter(([path]) => !files.some((file) => file.path === path)).map(([path, missingNotes]) => <div key={path} className="mt-3">
        <p className="truncate px-1 text-xs text-ink-faint">{path} · no longer in diff</p>
        <Annotations notes={missingNotes} draft={draft} showNewDraft={false} outdated actions={actions} className="pl-1" />
      </div>)}
    </SidePanelScroll>
    {footer}
  </>

  return <div ref={surface} className="flex h-full">
    {claim
      ? <SidebarTakeoverContent claim={claim} title="Changes" detail={root}>
        <nav aria-label="Changed files" className="flex min-h-0 flex-1 flex-col">{sidebar}</nav>
      </SidebarTakeoverContent>
      : <nav aria-label="Changed files" className={cn("mb-3 ml-3 flex w-72 shrink-0 flex-col border border-divider/50", SIDEBAR_CARD_CLASS)}>{sidebar}</nav>}
    <div className="flex min-w-0 flex-1 flex-col">
      <div className="flex h-7 shrink-0 items-center gap-3 px-3 text-[10px] text-ink-faint">
        {claim && !(claim.isOpen && claim.isCovering) && <button type="button" onClick={() => claim.show({ isOpen: true, isCovering: true })}
          className={cn("flex shrink-0 items-center gap-1 rounded-md px-1.5 py-0.5 text-ink-muted transition-colors hover:bg-hover hover:text-ink", FOCUS_RING)}>
          <ListTree aria-hidden className="h-3 w-3" />Changed files
        </button>}
        <span className="min-w-0 flex-1 truncate">{editedPath ?? ""}</span>
        {start && <ViewSwitch label="Compare with" value={start.value} onChange={start.onChange} options={DIFF_STARTS} className="flex shrink-0 gap-0.5" buttonClass={cn("rounded px-1.5 py-0.5", FOCUS_RING)} activeClass="text-ink" inactiveClass="hover:text-ink" />}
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
      {selectionAction && !isEditing && !asked && isTabActive && <PassageActions
        bounds={selectionAction.bounds}
        onAsk={renderAsk && (() => setAsked(takeSelection(selectionAction)))}
        onComment={() => setDraft({ anchor: takeSelection(selectionAction).anchor, noteId: null, comment: "" })}
      />}
      {asked && renderAsk?.({ passage: askedPassage(asked), isHidden: !isTabActive, onClose: () => setAsked(null) })}
    </div>
  </div>
}
