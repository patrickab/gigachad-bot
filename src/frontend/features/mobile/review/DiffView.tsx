// A branch's changes at phone width: one card per file that opens to its unified diff, lines wrapped instead of scrolled
// sideways. A tap on a line writes a comment on it; the comments go out together as one review.
// - The review session is the desktop's (`useReviewSession`): comments are kept per branch and shared with it
// - A long file shows its first `LINES_SHOWN` lines until the user asks for the rest
// - In the performance records it is the surface `diff`, sized by its files, and ends `open_diff`
"use client"

import { Fragment, memo, useEffect, useMemo, useState } from "react"
import { ChevronRight } from "lucide-react"
import type { BranchDiffFile } from "@/features/editor/diff/branchPatch"
import { anchorAt, locateNote, type ReviewNote } from "@/features/editor/diff/review"
import { NO_NOTES, type Draft, type ReviewActions, type useReviewSession } from "@/features/editor/diff/useReviewSession"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { ErrorText } from "@/components/ui/ErrorText"
import type { PatchLine } from "@/lib/diff"
import { interactionPainted } from "@/lib/perf"
import { baseName, dirName } from "@/lib/paths"
import { cn } from "@/lib/utils"
import { BottomSheet, EmptyNote, FIELD, PRIMARY_BUTTON, QUIET_BUTTON, useShownSurface } from "../ui"

const LINES_SHOWN = 300

const LINE_CLASS: Record<PatchLine["kind"], string> = {
  hunk: "bg-surface text-ink-faint",
  added: "bg-diff-added/10 text-diff-added",
  removed: "bg-diff-removed/10 text-diff-removed",
  context: "text-ink-muted",
  note: "italic text-ink-faint",
}
const SIGN: Partial<Record<PatchLine["kind"], string>> = { added: "+", removed: "-" }

type ReviewSession = Pick<ReturnType<typeof useReviewSession>, "notes" | "notesByPath" | "draft" | "actions" | "send" | "sending" | "sendError">

export function LineCounts({ added, removed }: { added: number | null; removed: number | null }) {
  return (
    <span className="flex shrink-0 gap-1.5 text-xs tabular-nums">
      <span className="text-diff-added">+{added ?? 0}</span>
      <span className="text-diff-removed">−{removed ?? 0}</span>
    </span>
  )
}

function NoteCard({ note, actions }: { note: ReviewNote; actions: ReviewActions }) {
  const { id, comment, ...anchor } = note
  return (
    <button type="button" onClick={() => actions.startDraft({ anchor, noteId: id, comment })}
      className="mx-2 my-1.5 block min-h-11 w-[calc(100%-1rem)] whitespace-pre-wrap rounded-xl border border-divider bg-surface-elevated px-3 py-2 text-left font-sans text-sm text-ink">
      {comment}
    </button>
  )
}

const FileLines = memo(function FileLines({ path, lines, notes, actions }: { path: string; lines: PatchLine[]; notes: ReviewNote[]; actions: ReviewActions }) {
  const [isWhole, setWhole] = useState(false)
  const notesAt = useMemo(() => {
    const placed = new Map<number | null, ReviewNote[]>()
    for (const note of notes) {
      const index = locateNote(note, lines)
      placed.set(index, [...(placed.get(index) ?? []), note])
    }
    return placed
  }, [notes, lines])
  const shown = isWhole ? lines : lines.slice(0, LINES_SHOWN)
  return (
    <div className="pb-1 font-mono text-xs leading-5">
      {notesAt.get(null)?.map((note) => <NoteCard key={note.id} note={note} actions={actions} />)}
      {shown.map((line, index) => {
        const side = line.kind === "removed" ? "old" : "new"
        const anchor = anchorAt(path, lines, index, side)
        return (
          <Fragment key={index}>
            <div
              role={anchor ? "button" : undefined}
              tabIndex={anchor ? 0 : undefined}
              onClick={anchor ? () => actions.startDraft({ anchor, noteId: null, comment: "" }) : undefined}
              onKeyDown={anchor ? (event) => { if (event.key === "Enter") actions.startDraft({ anchor, noteId: null, comment: "" }) } : undefined}
              className={cn("flex", anchor && "active:bg-hover", LINE_CLASS[line.kind])}
            >
              <span className="w-10 shrink-0 select-none pr-2 text-right tabular-nums text-ink-faint">{line.newNumber ?? line.oldNumber}</span>
              <span className="w-3 shrink-0 select-none">{SIGN[line.kind]}</span>
              <span className="min-w-0 flex-1 whitespace-pre-wrap break-all pr-2">{line.text}</span>
            </div>
            {notesAt.get(index)?.map((note) => <NoteCard key={note.id} note={note} actions={actions} />)}
          </Fragment>
        )
      })}
      {shown.length < lines.length && (
        <button type="button" onClick={() => setWhole(true)} className="min-h-11 w-full font-sans text-sm text-ink-subtle active:bg-hover">
          Show {lines.length - shown.length} more lines
        </button>
      )}
    </div>
  )
})

const STATUS_LABEL: Partial<Record<BranchDiffFile["status"], string>> = { added: "New", deleted: "Deleted" }

function FileCard({ file, notes, actions, startsOpen }: { file: BranchDiffFile; notes: ReviewNote[]; actions: ReviewActions; startsOpen: boolean }) {
  const [isOpen, setOpen] = useState(startsOpen)
  const { lines } = file.patch
  const status = STATUS_LABEL[file.status]
  return (
    <section aria-label={`Changes in ${file.path}`} className="rounded-2xl border border-divider bg-surface [overflow:clip]">
      <button type="button" aria-expanded={isOpen} onClick={() => setOpen((open) => !open)}
        className="sticky top-0 z-10 flex min-h-12 w-full items-center gap-2 bg-surface px-3 py-2 text-left active:bg-hover">
        <ChevronRight className={cn("h-4 w-4 shrink-0 text-ink-faint transition-transform", isOpen && "rotate-90")} aria-hidden="true" />
        <span className="min-w-0 flex-1">
          <span className="block truncate text-sm text-ink">{baseName(file.path)}</span>
          <span className="block truncate text-xs text-ink-faint">{[status, dirName(file.path)].filter(Boolean).join(" · ")}</span>
        </span>
        {notes.length > 0 && <span aria-label={`${notes.length} comments`} className="rounded-full bg-surface-elevated px-2 text-xs tabular-nums text-ink">{notes.length}</span>}
        <LineCounts added={file.added} removed={file.removed} />
      </button>
      {isOpen && (lines
        ? <FileLines path={file.path} lines={lines} notes={notes} actions={actions} />
        : <p className="px-3 pb-3 text-xs text-ink-faint">{file.isTooLarge ? "Too large to show here" : "No text diff for this file"}</p>)}
    </section>
  )
}

function CommentSheet({ draft, actions }: { draft: Draft; actions: ReviewActions }) {
  const [comment, setComment] = useState(draft.comment)
  const { path, line, lineText } = draft.anchor
  const { noteId } = draft
  return (
    <BottomSheet title={`${baseName(path)}:${line}`} isOpen onClose={actions.cancelDraft} footer={
      <div className="flex gap-2">
        {noteId !== null && <button type="button" className={QUIET_BUTTON} onClick={() => { actions.removeNote(noteId); actions.cancelDraft() }}>Delete</button>}
        <button type="button" disabled={!comment.trim()} className={cn(PRIMARY_BUTTON, "flex-1")} onClick={() => actions.saveDraft(draft, comment)}>{noteId === null ? "Add comment" : "Save"}</button>
      </div>
    }>
      <div className="flex flex-col gap-2 px-2 pb-1">
        <pre className="max-h-24 overflow-auto whitespace-pre-wrap break-all rounded-xl bg-hover px-3 py-2 font-mono text-xs text-ink-subtle">{lineText || " "}</pre>
        <textarea autoFocus aria-label="Comment" rows={3} value={comment} onChange={(event) => setComment(event.target.value)} className={cn(FIELD, "field-sizing-content max-h-[35dvh] resize-none")} />
      </div>
    </BottomSheet>
  )
}

/** `files` undefined while loading. `canSend` false: comments wait until their receiver takes messages. */
export function DiffView({ files, review, canSend = true }: { files: BranchDiffFile[] | undefined; review: ReviewSession; canSend?: boolean }) {
  const fileCount = files?.length
  useShownSurface("diff", { count: fileCount, isReady: false })
  useEffect(() => {
    if (fileCount !== undefined) interactionPainted("open_diff", "shown", { count: fileCount })
  }, [fileCount])
  if (!files) return <LoadingPlaceholder />
  if (files.length === 0) return <EmptyNote>No changes</EmptyNote>
  const added = files.reduce((total, file) => total + (file.added ?? 0), 0)
  const removed = files.reduce((total, file) => total + (file.removed ?? 0), 0)
  const { notes, notesByPath, draft, actions, send, sending, sendError } = review
  return (
    <div className="flex flex-col gap-2 px-3 pb-4">
      <p className="flex items-center gap-3 px-1 text-xs text-ink-subtle">{files.length} {files.length === 1 ? "file" : "files"}<LineCounts added={added} removed={removed} /></p>
      {files.map((file) => <FileCard key={file.path} file={file} notes={notesByPath.get(file.path) ?? NO_NOTES} actions={actions} startsOpen={files.length === 1} />)}
      {notes.length > 0 && (
        <div className="sticky bottom-3 z-20 flex flex-col items-center gap-1">
          <ErrorText className="rounded-full bg-surface px-3 py-1">{sendError}</ErrorText>
          <button type="button" disabled={!canSend || sending} onClick={() => void send()} className={cn(PRIMARY_BUTTON, "shadow-[var(--shadow-lg)]")}>
            Send review<span className="tabular-nums opacity-70">{notes.length}</span>
          </button>
        </div>
      )}
      {draft && <CommentSheet key={`${draft.noteId}${draft.anchor.path}${draft.anchor.line}`} draft={draft} actions={actions} />}
    </div>
  )
}
