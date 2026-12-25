// Point and comment: select a passage in any rendered content, then ask about it or comment on it. The one primitive for it.
// - A viewer plugs in with its root element and `read`, which tells the selected passage and where it is from; what a question
//   or comment does is the owner's: the chat asks `/btw` and stages comments as composer chips
// - `passageMessage` is the text both send, so every source reads the same to the agent
// - The PDF assistant and the diff review still have their own notes; they share `SelectionBubble` and (PDF) `SelectionCard`
"use client"

import { useMemo, useState, type KeyboardEvent } from "react"
import { ErrorText } from "@/components/ui/ErrorText"
import { SelectionBubble } from "@/components/ui/SelectionBubble"
import { SelectionCard } from "@/components/ui/SelectionCard"
import { useTabActive } from "@/contexts/TabContext"
import { useSelectionAction } from "@/hooks/useSelectionAction"
import { describeError, isModKey } from "@/lib/utils"

export interface Passage {
  /** The selected text as Markdown. */
  text: string
  /** Where it is from as the agent knows it, e.g. "your reply". */
  source: string
  /** Bounds of the selection's last line, see `lastLineBounds`. */
  bounds: DOMRect
}

/**
 * `note` with the passage it is about, as sent to an agent.
 *
 * - The note leads: lists show a message by its start
 * - Except a note that starts with `/` or `!`: leading the message, it would run as a command, `!` once the message is taken back into the draft
 */
export function passageMessage({ text, source }: Passage, note: string): string {
  const quote = `About this passage of ${source}:\n\n${text.split("\n").map((line) => `> ${line}`.trimEnd()).join("\n")}`
  return /^\s*[/!]/.test(note) ? `${quote}\n\n${note}` : `${note}\n\n${quote}`
}

const BUTTON = "rounded-full px-3 py-1 text-xs text-ink-muted transition-colors hover:bg-hover hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted disabled:pointer-events-none disabled:opacity-40"

interface PassageCommentsProps {
  /** Holds the content; the selection is read on a pointer or key release inside it. */
  root: HTMLElement
  /** The selected passage inside `root`, null when the selection is none to comment on. */
  read: (root: HTMLElement) => Passage | null
  onComment: (passage: Passage, note: string) => void
  /** Rejects when the question was not taken: the card keeps it and says why. Absent, only comments are offered. */
  onAsk?: (passage: Passage, question: string) => Promise<void>
}

/** The bubble at a selected passage and the card it opens: Enter comments, Ctrl+Enter asks. Remount it (`key`) for another content. */
export function PassageComments({ root, read, onComment, onAsk }: PassageCommentsProps) {
  const isTabActive = useTabActive()
  const { selected, clear } = useSelectionAction(useMemo(() => ({ current: root }), [root]), read)
  const [passage, setPassage] = useState<Passage | null>(null)
  // In a background tab the card stays mounted: it holds what was typed, and a refused question comes back to it
  if (passage) return <PassageCard isHidden={!isTabActive} passage={passage} onComment={onComment} onAsk={onAsk} onClose={() => setPassage(null)} />
  return isTabActive && selected && <SelectionBubble bounds={selected.bounds} label="Comment on selection" onActivate={() => { setPassage(selected); clear() }} />
}

function PassageCard({ passage, isHidden, onComment, onAsk, onClose }: Omit<PassageCommentsProps, "root" | "read"> & { passage: Passage; isHidden: boolean; onClose: () => void }) {
  const [text, setText] = useState("")
  const [isAsking, setAsking] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const note = text.trim()
  const comment = () => {
    if (!note || isAsking) return
    onComment(passage, note)
    onClose()
  }
  const ask = async () => {
    if (!onAsk || !note || isAsking) return
    setAsking(true)
    setError(null)
    try {
      await onAsk(passage, note)
      onClose()
    } catch (reason) {
      setError(describeError(reason))
      setAsking(false)
    }
  }
  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key !== "Enter" || event.shiftKey || event.nativeEvent.isComposing) return
    event.preventDefault()
    if (isModKey(event) && onAsk) void ask()
    else comment()
  }
  return (
    <SelectionCard
      bounds={passage.bounds}
      label="Comment on selection"
      quote={passage.text}
      isHidden={isHidden}
      onClose={() => { if (!isAsking) onClose() }}
      // A press beside it, e.g. to read on, never drops what was typed
      onPressOutside={() => { if (!note) onClose() }}
    >
      <textarea
        autoFocus
        aria-label="Comment or question"
        rows={2}
        value={text}
        readOnly={isAsking}
        onChange={(event) => setText(event.target.value)}
        onKeyDown={onKeyDown}
        className="max-h-60 min-h-0 w-full resize-none bg-transparent px-3 py-2 text-sm leading-6 text-ink outline-none [field-sizing:content]"
      />
      <ErrorText className="px-3 pb-1">{error}</ErrorText>
      <div className="flex shrink-0 justify-end gap-1 px-2 pb-2">
        {onAsk && <button type="button" disabled={!note || isAsking} onClick={() => void ask()} className={BUTTON}>{isAsking ? "Asking…" : "Ask"}</button>}
        <button type="button" disabled={!note || isAsking} onClick={comment} className={`${BUTTON} bg-hover text-ink`}>Comment</button>
      </div>
    </SelectionCard>
  )
}
