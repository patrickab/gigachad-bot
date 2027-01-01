// The diff view: the changed files as a tree, in the app's sidebar where there is one, beside one section of diff and
// review comments per file.
"use client"

import { useCallback, useEffect, useRef, useState, type ReactNode } from "react"
import { ListTree, X } from "lucide-react"
import { PassageActions } from "@/components/content/passages/PassageActions"
import type { AskProps } from "@/components/content/passages/Passages"
import { wholeWords } from "@/components/content/passages/shownText"
import { ErrorText } from "@/components/ui/ErrorText"
import { SIDEBAR_CARD_CLASS, SidePanelScroll } from "@/components/ui/SidePanel"
import { SidebarTakeoverContent, useSidebarTakeover } from "@/components/ui/SidebarTakeover"
import { ViewSwitch } from "@/components/ui/ViewSwitch"
import { useTabActive } from "@/contexts/TabContext"
import { useLiveSelection } from "@/hooks/useSelectionAction"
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
import { useDrawnRows } from "./useDrawnRows"
import { NO_NOTES, type Draft, type ReviewActions } from "./useReviewSession"
import type { FilePatch } from "./useRootDiff"


export type DiffSurfaceFile = RootDiffFiles["files"][number] & { isTooLarge?: boolean }

// Stable while the first read runs, so the memoized tree skips renders
const NO_FILES: DiffSurfaceFile[] = []

const noEdit = () => {}

/** What a branch's current state is compared with. */
export interface DiffStartChoice {
  value: DiffStart
  onChange: (start: DiffStart) => void
}

const DIFF_STARTS = [["target", "Target branch"], ["session", "Session start"]] as const

export interface DiffReview {
  notesByPath: Map<string, ReviewNote[]>
  draft: Draft | null
  setDraft: (draft: Draft) => void
  actions: ReviewActions
  patches: Record<string, FilePatch>
}

function askedPassage({ anchor, bounds, lines }: SelectedComment): AskProps["passage"] {
  const text = anchor.selectedText ?? anchor.lineText
  const name = anchor.side === "old" ? `${anchor.path} before the change` : anchor.path
  return { document: { key: anchor.path, name, isReadable: anchor.side === "new" }, text, lines, bounds, anchor: { quote: text, before: "", after: "", at: 0, hash: "" } }
}

function useDiffRecords({ files, patches, unavailable, isInFront, isLayoutKnown, isComplete }: {
  files: DiffSurfaceFile[] | undefined
  patches: Record<string, FilePatch>
  unavailable: string | undefined
  isInFront: boolean
  isLayoutKnown: boolean
  /** All that was read is drawn. */
  isComplete: boolean
}) {
  const fileCount = files?.length
  const firstFile = files?.[0]
  const isFirstPatchRead = !firstFile || firstFile.isTooLarge || patches[firstFile.path] !== undefined
  const hasContent = files !== undefined && isFirstPatchRead && isLayoutKnown

  useEffect(() => {
    if (isInFront && fileCount !== undefined) return showSurface("diff", fileCount)
  }, [isInFront, fileCount])
  useEffect(() => {
    if (unavailable) cancelInteraction("open_diff")
    else if (isInFront && hasContent) {
      interactionPainted("open_diff", "first", { count: fileCount })
      if (isComplete) interactionPainted("open_diff", "shown", { count: fileCount })
    }
  }, [unavailable, isInFront, hasContent, isComplete, fileCount])
}

/** While a file opens or is edited, no other file can be selected. */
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
 * - `files` is undefined until a list was read and keeps its identity while unchanged; `unavailable` says why there is no diff
 * - `root` names the folder or branch
 * - Comments whose line or file left the diff show above their file or under the tree
 * - Left and right arrows jump between comments
 */
export function DiffSurface({ files, root, review, unavailable, editing, renderAsk, onClose, isShown = true, start, heading, headerAction }: {
  files: DiffSurfaceFile[] | undefined
  root: string
  review: DiffReview
  unavailable?: string
  editing?: DiffEditing
  renderAsk?: (props: AskProps) => ReactNode
  /** Closes the diff: the button in its top row, or the user shuts the sidebar on its files. Without it, or while a file is edited, shutting the sidebar only hides the files. Keep it stable. */
  onClose?: () => void
  /** False while e.g. another panel tab hides it or its panel shuts: the sidebar is then given back. */
  isShown?: boolean
  start?: DiffStartChoice
  /** What the diff compares, at the left of its top row. */
  heading?: string
  headerAction?: ReactNode
}) {
  const scrollContainer = useRef<HTMLDivElement>(null)
  const fileList = useRef<HTMLDivElement>(null)
  const shown = files ?? NO_FILES
  const editedPath = editing?.editedPath ?? null
  const isEditing = editedPath !== null
  const isOpening = !!editing && editing.openingPath !== null
  const isBlocked = isEditing || isOpening
  const { selected, registerSection, jumpToFile, trackScroll } = useDiffScroll(scrollContainer, shown, isBlocked)
  const { layout, choose: chooseLayout, split } = useDiffLayout(scrollContainer)
  const { notesByPath, draft, setDraft, actions, patches } = review
  const { rowLimitOf, isComplete, drawAll } = useDrawnRows(scrollContainer, files, patches)
  const { selected: selectionAction, clear: clearSelectionAction } = useLiveSelection(scrollContainer, (container) => selectedComment(container, patches))

  const isTabActive = useTabActive()
  const surface = useRef<HTMLDivElement>(null)
  const claim = useSidebarTakeover(surface, isTabActive && isShown, isEditing ? undefined : onClose)
  useDiffRecords({ files, patches, unavailable, isInFront: isTabActive && isShown, isLayoutKnown: split !== null, isComplete })
  const [asked, setAsked] = useState<SelectedComment | null>(null)
  // The card or comment opened on it replaces the selection, grown to whole words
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
    drawAll()
    jumpToFile(path)
  }, [isBlocked, clearEditError, drawAll, jumpToFile])

  const placeholder = unavailable ?? (!files ? "Loading changes" : files.length === 0 ? "No changes" : null)

  const sidebar = <>
    <SidePanelScroll hasTopLine={claim !== null} className="px-2 py-3" scrollerRef={fileList}>
      {shown.length > 0 && <ChangeSummary files={shown} />}
      <ChangedFiles files={shown} activePath={activePath} onSelect={selectFile} root={root} notesByPath={notesByPath} scrollerRef={fileList} hidesLabel={claim !== null} />
      {files && [...notesByPath].filter(([path]) => !files.some((file) => file.path === path)).map(([path, missingNotes]) => <div key={path} className="mt-3">
        <p className="truncate px-1 text-xs text-ink-faint">{path} · no longer in diff</p>
        <Annotations notes={missingNotes} draft={draft} showNewDraft={false} outdated actions={actions} className="pl-1" />
      </div>)}
    </SidePanelScroll>
  </>

  return <div ref={surface} className="flex h-full">
    {claim
      ? <SidebarTakeoverContent claim={claim} title="Changes" detail={root}>
        <nav aria-label="Changed files" className="flex min-h-0 flex-1 flex-col">{sidebar}</nav>
      </SidebarTakeoverContent>
      : <nav aria-label="Changed files" className={cn("mb-3 ml-3 flex w-72 shrink-0 flex-col border border-divider/50", SIDEBAR_CARD_CLASS)}>{sidebar}</nav>}
    <div className="flex min-w-0 flex-1 flex-col">
      <div className="flex h-9 shrink-0 items-center gap-3 px-4 text-[10px] text-ink-faint">
        {claim && !(claim.isOpen && claim.isCovering) && <button type="button" onClick={() => claim.show({ isOpen: true, isCovering: true })}
          className="flex shrink-0 items-center gap-1 rounded-md px-1.5 py-0.5 text-ink-muted transition-colors hover:bg-hover hover:text-ink">
          <ListTree aria-hidden className="h-3 w-3" />Changed files
        </button>}
        <span className="min-w-0 flex-1 truncate text-xs text-ink-muted">{editedPath ?? heading}</span>
        {headerAction}
        {start && <ViewSwitch label="Compare with" value={start.value} onChange={start.onChange} options={DIFF_STARTS} className="flex shrink-0 gap-0.5" buttonClass="rounded px-1.5 py-0.5" activeClass="text-ink" inactiveClass="hover:text-ink" />}
        {isEditing ? <span>HEAD · working file · :w saves · :qa returns</span> : <ViewSwitch label="Diff layout" value={layout} onChange={chooseLayout} options={LAYOUTS.map((option) => [option, option] as const)} className="flex shrink-0 gap-0.5" buttonClass="rounded px-1.5 py-0.5 capitalize" activeClass="text-ink" inactiveClass="hover:text-ink" />}
        {onClose && <button type="button" aria-label="Close diff" onClick={onClose} className="-mr-1 shrink-0 rounded p-1 text-ink-subtle transition-colors hover:bg-hover hover:text-ink"><X aria-hidden className="h-3.5 w-3.5" /></button>}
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
          drawAll()
          jumpToNote(event.currentTarget, arrow)
        }}
        className={cn("@container min-h-0 flex-1 overflow-y-auto px-4 pb-4 focus-visible:-outline-offset-1", isEditing && "hidden")}
      >
        {placeholder !== null ? <Placeholder>{placeholder}</Placeholder>
          : <div className="flex w-full flex-col gap-4">
            {split !== null && shown.map((file, index) => rowLimitOf(index) > 0 && <FileSection
              key={file.path} path={file.path} added={file.added} removed={file.removed} patch={patches[file.path]} isTooLarge={file.isTooLarge}
              editable={!!editing && editing.isEditable(file)} opening={isOpening} openingThis={editing?.openingPath === file.path}
              onEdit={editing?.editFile ?? noEdit} register={registerSection}
              split={split} rowLimit={rowLimitOf(index)} notes={notesByPath.get(file.path) ?? NO_NOTES} draft={draft?.anchor.path === file.path ? draft : null}
              actions={actions}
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
