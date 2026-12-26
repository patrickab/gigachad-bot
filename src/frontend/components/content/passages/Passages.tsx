// Ask about or comment on text selected in rendered content: the one primitive for it.
// - A surface names its root, who receives the comments, and `read`: what the selected range is and where it is from
// - Comments wait in `commentStore` and stay highlighted; `CommentTray` or a composer sends them (`commentsMessage`)
// - The highlights are no elements, so presses and hovers on them are found by their place. A press on one opens its note
//   before the content sees it (a press on rendered Markdown would open the block editor)
"use client"

import { useEffect, useEffectEvent, useMemo, useState, type ReactNode } from "react"
import { useTabActive } from "@/contexts/TabContext"
import { useEventListener } from "@/hooks/useEventListener"
import { lastLineBounds, useSelectionAction } from "@/hooks/useSelectionAction"
import { addComment, removeComment, updateComment, useComments } from "./commentStore"
import { REVEAL_COMMENT } from "./CommentTray"
import { anchorAt, type LineRange, type PassageAnchor, type PassageDocument } from "./passage"
import { PassageActions } from "./PassageActions"
import { NoteCard } from "./PassageCards"
import { offsetsOf, shownText, wholeWords } from "./shownText"
import { markAt, usePassageMarks, type PassageScopes } from "./usePassageMarks"

export type { PassageScopes }

/** What a surface knows about a selected range. */
export interface ReadPassage {
  document: PassageDocument
  /** As the agent reads it: Markdown, formulas as LaTeX. */
  text: string
  lines?: LineRange | null
  page?: number
}

export interface SelectedPassage extends ReadPassage { anchor: PassageAnchor; bounds: DOMRect }

/** What an ask surface draws at the passage, `AskCard` with its own way to an answer. */
export interface AskProps { passage: SelectedPassage; isHidden: boolean; onClose: () => void }

interface PassagesProps {
  root: HTMLElement
  /** Whose comments these are, see `commentStore`. */
  recipient: string
  read: (range: Range) => ReadPassage | null
  /** The document `root` shows alone: its comments follow its text, and one whose passage is gone is marked. */
  documentKey?: string
  /** `root` may show only a part of the document: a passage it does not show says nothing about the comment. */
  isPartial?: boolean
  /** Parts of `root` whose text is kept apart; without it the whole text is one. */
  scopes?: PassageScopes
  /** A comment was made at `range`: lets a surface add what it can only find out later. */
  onAdded?: (id: string, range: Range) => void
  /** Works out a comment's lines again after the text changed; null when the source cannot tell, the comment then goes without lines. */
  linesAt?: (range: Range) => LineRange | null
  /** False where nobody takes comments. Default true. */
  canComment?: boolean
  /** False while `root` is out of sight within its tab, e.g. in a shut panel: its cards hide. Default true. */
  isShown?: boolean
  renderAsk?: (props: AskProps) => ReactNode
  /** Where the comment under the pointer or being read is, null once it is left. */
  onPoint?: (range: Range | null) => void
}

type Open = { kind: "ask" | "new"; passage: SelectedPassage } | { kind: "edit"; id: string; bounds: DOMRect }

/** The mark of the passage whose card is open, which is no comment yet. */
const DRAFT = "draft"

/** Where a press has its own meaning. */
const OWN_PRESS = "a, button, input, textarea, summary, .gc-markdown-block-editor, [data-passage-ui]"

export function Passages({ root, recipient, read, documentKey, isPartial = false, scopes, onAdded, linesAt, canComment = true, isShown = true, renderAsk, onPoint }: PassagesProps) {
  const isTabActive = useTabActive()
  const isInFront = isTabActive && isShown
  const stored = useComments(recipient)
  const comments = useMemo(() => documentKey === undefined ? stored : stored.filter(({ document }) => document.key === documentKey), [stored, documentKey])
  const [open, setOpen] = useState<Open | null>(null)
  const [pointed, setPointed] = useState<string | null>(null)
  const draft = open !== null && open.kind !== "edit" ? open.passage : null
  const activeId = draft ? DRAFT : open?.kind === "edit" ? open.id : pointed
  // The passage being written about is marked as well: the selection went with the focus
  const marked = useMemo(() => draft ? [...comments, { id: DRAFT, note: "", lines: null, ...draft }] : comments, [comments, draft])
  const marks = usePassageMarks(root, marked, activeId, scopes)

  const readSelection = (container: HTMLElement): SelectedPassage | null => {
    const selection = window.getSelection()
    if (!selection || selection.isCollapsed || selection.rangeCount === 0) return null
    const range = selection.getRangeAt(0)
    if (!container.contains(range.startContainer)) return null
    const scope = scopes ? scopes.of(range.startContainer) : container
    if (!scope) return null
    const shown = shownText(scope)
    const offsets = offsetsOf(shown, range)
    const passage = offsets && read(range)
    return passage && { ...passage, anchor: anchorAt(shown.text, offsets.from, offsets.to), bounds: lastLineBounds(range) }
  }
  const { selected, clear } = useSelectionAction(useMemo(() => ({ current: root }), [root]), readSelection)

  // The marks are where the comments are now: what the agent is told follows them
  const follow = useEffectEvent(() => {
    if (documentKey === undefined || isPartial) return
    const ranges = new Map(marks.map(({ id, range }) => [id, range]))
    for (const comment of comments) {
      const { id, lines, isChanged = false } = comment
      if (scopes && !scopes.find(root, comment)) continue
      const range = ranges.get(id)
      if (!range) {
        if (!isChanged) updateComment(recipient, id, { isChanged: true })
        continue
      }
      const now = linesAt ? linesAt(range) : lines
      if (isChanged || now?.start !== lines?.start || now?.end !== lines?.end) updateComment(recipient, id, { lines: now, isChanged: false })
    }
  })
  // Not before the first search: until then no comment has a mark
  const [firstMarks] = useState(marks)
  useEffect(() => { if (marks !== firstMarks) follow() }, [marks, firstMarks])

  const pointAt = useEffectEvent((id: string | null) => onPoint?.(marks.find((mark) => mark.id === id)?.range ?? null))
  // With the marks: a draft's is found a frame after its card opened
  const hasActiveMark = marks.some(({ id }) => id === activeId)
  useEffect(() => { pointAt(hasActiveMark ? activeId : null) }, [activeId, hasActiveMark])
  useEffect(() => () => pointAt(null), [])

  const rootRef = useMemo(() => ({ current: root }), [root])
  useEventListener(rootRef, "pointermove", (event) => {
    const mark = marks.length > 0 ? markAt(marks, event.clientX, event.clientY) : null
    root.classList.toggle("gc-comment-pointed", mark !== null)
    setPointed(mark?.id ?? null)
  })
  useEventListener(rootRef, "pointerleave", () => { root.classList.remove("gc-comment-pointed"); setPointed(null) })
  useEventListener(rootRef, "click", (event) => {
    if (marks.length === 0 || (event.target as Element).closest(OWN_PRESS) || window.getSelection()?.isCollapsed === false) return
    const mark = markAt(marks, event.clientX, event.clientY)
    if (!mark || mark.id === DRAFT) return
    event.preventDefault()
    event.stopPropagation()
    setOpen({ kind: "edit", id: mark.id, bounds: lastLineBounds(mark.range) })
  }, { capture: true })

  useEventListener("window", REVEAL_COMMENT as "resize", (event) => {
    const id = (event as unknown as CustomEvent<string>).detail
    const mark = marks.find((candidate) => candidate.id === id)
    if (!mark || !isInFront) return
    mark.range.startContainer.parentElement?.scrollIntoView({ block: "center" })
    setPointed(id)
  })

  const close = () => setOpen(null)
  const edited = open?.kind === "edit" ? comments.find(({ id }) => id === open.id) : undefined
  if (open?.kind === "ask" && renderAsk) return renderAsk({ passage: open.passage, isHidden: !isInFront, onClose: close })
  if (open?.kind === "new") {
    const { bounds, document, text, lines = null, page, anchor } = open.passage
    return <NoteCard bounds={bounds} quote={text} isHidden={!isInFront} onClose={close} onSave={(note) => {
      const range = marks.find(({ id }) => id === DRAFT)?.range
      const id = addComment(recipient, { document, text, lines, page, anchor, note })
      if (range) onAdded?.(id, range)
    }} />
  }
  if (open?.kind === "edit" && edited) {
    return (
      <NoteCard
        key={edited.id}
        bounds={open.bounds}
        quote={edited.text}
        note={edited.note}
        isHidden={!isInFront}
        onClose={close}
        onSave={(note) => updateComment(recipient, edited.id, { note })}
        onRemove={() => removeComment(recipient, edited.id)}
      />
    )
  }
  if (!isInFront || !selected) return null
  const start = (kind: "ask" | "new") => () => {
    const selection = window.getSelection()
    // Whole words only now: while selecting, the keyboard could not leave a word again. `read` looks at the selection itself
    if (selection && selection.rangeCount > 0 && !selection.isCollapsed) {
      const { startContainer, startOffset, endContainer, endOffset } = wholeWords(selection.getRangeAt(0))
      selection.setBaseAndExtent(startContainer, startOffset, endContainer, endOffset)
    }
    setOpen({ kind, passage: readSelection(root) ?? selected })
    clear()
    selection?.removeAllRanges()
  }
  return <PassageActions bounds={selected.bounds} onAsk={renderAsk && start("ask")} onComment={canComment ? start("new") : undefined} />
}
