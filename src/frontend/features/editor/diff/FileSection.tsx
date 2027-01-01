// One file of a diff, unified or split, with its review comments under their lines.
import { memo, useMemo, type CSSProperties } from "react"
import { toSplitRows, type PatchLine } from "@/lib/diff"
import { cn } from "@/lib/utils"
import { LineCountLabel } from "./diffTree"
import { locateNote, type ReviewNote, type ReviewSide } from "./review"
import { Annotations } from "./ReviewAnnotations"
import { NO_NOTES, type Draft, type ReviewActions } from "./useReviewSession"
import type { FilePatch } from "./useRootDiff"

type PlacedNotes = { byIndex: Map<number, ReviewNote[]>; outdated: ReviewNote[]; draftIndex: number | null }

const LINE_CLASS: Record<PatchLine["kind"], string> = {
  hunk: "bg-surface text-ink-faint",
  added: "bg-diff-added/10 text-diff-added",
  removed: "bg-diff-removed/10 text-diff-removed",
  context: "text-ink-muted",
  note: "text-ink-faint italic",
}

const SIGN: Partial<Record<PatchLine["kind"], string>> = { added: "+", removed: "-" }

const NUMBER_CLASS = "w-12 shrink-0 select-none pr-2 text-right tabular-nums text-ink-faint"

// Lines fade out below the stuck header instead of being cut; at rest the fade covers only the line list's top padding
const HEADER_FADE_CLASS = "after:pointer-events-none after:absolute after:inset-x-0 after:top-full after:h-4 after:bg-linear-to-b after:from-[var(--surface-elevated)] after:to-transparent"

// Heights of a section's parts, in rem as the text they hold
const HEADER_HEIGHT_REM = 2
const LIST_TOP_PADDING_REM = 1
const LIST_BOTTOM_PADDING_REM = 0.5
const LINE_HEIGHT_REM = 1.25

const HEADER_STYLE: CSSProperties = { height: `${HEADER_HEIGHT_REM}rem` }
const LINE_LIST_STYLE: CSSProperties = {
  paddingTop: `${LIST_TOP_PADDING_REM}rem`,
  paddingBottom: `${LIST_BOTTOM_PADDING_REM}rem`,
  lineHeight: `${LINE_HEIGHT_REM}rem`,
}

/** Lets the browser skip an off-screen section, reserving its exact height; undefined where the height is unknown. */
// Split lines wrap, and WebKit then jumps on a wrong guess (bugs.webkit.org 335846). No `auto` size: the last drawn
// height would outlive lines that changed off screen
export function offScreenStyle({ lineCount, split, hasNotes }: { lineCount: number | null; split: boolean; hasNotes: boolean }): CSSProperties | undefined {
  if (lineCount === null || split || hasNotes) return undefined
  const height = HEADER_HEIGHT_REM + LIST_TOP_PADDING_REM + LIST_BOTTOM_PADDING_REM + lineCount * LINE_HEIGHT_REM
  return { contentVisibility: "auto", containIntrinsicBlockSize: `${height}rem` }
}

function placeNotes(notes: ReviewNote[], draft: Draft | null, lines: PatchLine[]): PlacedNotes {
  const byIndex = new Map<number, ReviewNote[]>()
  const outdated: ReviewNote[] = []
  for (const note of notes) {
    const index = locateNote(note, lines)
    if (index === null) outdated.push(note)
    else byIndex.set(index, [...(byIndex.get(index) ?? []), note])
  }
  const draftIndex = draft && draft.noteId === null ? locateNote(draft.anchor, lines) : null
  return { byIndex, outdated, draftIndex }
}

type PatchViewProps = { path: string; lines: PatchLine[]; rowLimit: number; split: boolean; placed: PlacedNotes; draft: Draft | null; actions: ReviewActions }

// Memoized: a patch keeps its `lines` array until its file changes, so polls and scrolling skip the large line lists
const PatchView = memo(function PatchView({ path, lines, rowLimit, split, placed, draft, actions }: PatchViewProps) {
  const rows = useMemo(() => split ? toSplitRows(lines).slice(0, rowLimit) : null, [split, lines, rowLimit])
  // Runs for every line, so a line without notes gets no element of its own for them
  const annotations = (index: number | null, className: string) => {
    if (index === null || (!placed.byIndex.has(index) && placed.draftIndex !== index)) return null
    return <Annotations
      key={`notes-${index}`} notes={placed.byIndex.get(index) ?? NO_NOTES} draft={draft} showNewDraft={placed.draftIndex === index}
      outdated={false} actions={actions} className={className}
    />
  }

  if (rows) {
    const cell = (index: number | null, side: ReviewSide) => {
      const line = index === null ? null : lines[index]!
      if (!line) return <div className="bg-surface/40" />
      const number = side === "old" ? line.oldNumber : line.newNumber
      return <div className={`flex min-w-0 ${LINE_CLASS[line.kind]}`}>
        <span className={NUMBER_CLASS}>{number}</span>
        <span className="w-4 shrink-0 select-none text-center text-ink-faint">{SIGN[line.kind]}</span>
        <span data-diff-code data-path={path} data-index={index} data-side={side} data-column={side} className="min-w-0 whitespace-pre-wrap break-all pr-4">{line.text}</span>
      </div>
    }
    return <div className="font-mono text-xs" style={LINE_LIST_STYLE}>
      {rows.flatMap((row, position) => "full" in row
        ? <div key={position} className={`pl-16 ${LINE_CLASS[lines[row.full]!.kind]}`}>{lines[row.full]!.text}</div>
        : [
          <div key={position} className="grid grid-cols-2">{cell(row.old, "old")}{cell(row.new, "new")}</div>,
          annotations(row.old, "pl-16"),
          row.new !== row.old && annotations(row.new, "pl-16"),
        ])}
    </div>
  }

  return <div className="w-max min-w-full font-mono text-xs" style={LINE_LIST_STYLE}>
    {lines.slice(0, rowLimit).flatMap((line, index) => {
      const side: ReviewSide = line.kind === "removed" ? "old" : "new"
      return [
        <div key={index} className={`flex ${LINE_CLASS[line.kind]}`}>
          <span className={NUMBER_CLASS}>{line.oldNumber}</span>
          <span className={NUMBER_CLASS}>{line.newNumber}</span>
          <span className="w-4 shrink-0 select-none text-center text-ink-faint">{SIGN[line.kind]}</span>
          <span data-diff-code data-path={path} data-index={index} data-side={side} data-column="unified" className="whitespace-pre pr-4">{line.text}</span>
        </div>,
        annotations(index, "sticky left-0 w-[min(44rem,100cqw)] pl-28"),
      ]
    })}
  </div>
})

// Pass primitives or stable references, else every poll renders the large line lists again
export const FileSection = memo(function FileSection({ path, added, removed, patch, isTooLarge = false, editable, opening, openingThis, onEdit, register, split, rowLimit, notes, draft, actions }: {
  path: string; added: number | null; removed: number | null; patch: FilePatch | undefined; isTooLarge?: boolean
  editable: boolean; opening: boolean; openingThis: boolean
  onEdit: (path: string) => void; register: (path: string, element: HTMLElement | null) => void
  split: boolean
  /** Draws only so many rows from the top, Infinity for all. */
  rowLimit: number
  notes: ReviewNote[]; draft: Draft | null; actions: ReviewActions
}) {
  const lines = patch?.lines ?? null
  const placed = useMemo(() => placeNotes(notes, draft, lines ?? []), [notes, draft, lines])
  const style = offScreenStyle({ lineCount: lines && Math.min(lines.length, rowLimit), split, hasNotes: notes.length > 0 || draft !== null })
  return <section aria-label={`Diff for ${path}`} ref={(element) => register(path, element)} style={style} className="relative min-h-24 shrink-0 rounded-xl border border-divider/50 bg-surface-elevated shadow-[var(--shadow-lg)] [overflow:clip] last:min-h-full">
    {/* Solid fill and square corners: code passing behind would show through. The section's clip rounds it at rest */}
    <h3 className={cn("sticky left-0 top-0 z-10 flex items-center gap-2 bg-[var(--surface-elevated)] px-3 py-2 font-mono text-xs text-ink-muted", HEADER_FADE_CLASS)} style={HEADER_STYLE}>
      <span className="min-w-0 flex-1 truncate">{path}</span>
      {added !== null && removed !== null && <span aria-label={`Line changes in ${path}`} className="flex shrink-0 gap-2 tabular-nums">
        <LineCountLabel counts={{ added, removed }} />
      </span>}
      {editable && <button
        disabled={opening}
        onClick={() => onEdit(path)}
        className="-my-1 shrink-0 rounded px-2 py-1 font-sans text-xs text-ink-faint hover:text-ink disabled:opacity-50"
      >{openingThis ? "Opening…" : "Edit diff"}</button>}
    </h3>
    {patch && <Annotations
      notes={placed.outdated} draft={draft} showNewDraft={false} outdated actions={actions}
      className="sticky left-0 w-[min(44rem,100cqw)] pl-3"
    />}
    {lines ? <div className="overflow-x-auto"><PatchView path={path} lines={lines} rowLimit={rowLimit} split={split} placed={placed} draft={draft} actions={actions} /></div> : <div className="px-3 py-6 text-xs text-ink-faint">
      {!patch ? "Loading diff" : patch.failed ? "Could not load diff" : isTooLarge ? "Too large to show here" : "No text diff for this file"}
    </div>}
  </section>
})
