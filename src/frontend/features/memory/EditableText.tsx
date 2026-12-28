// Text that is edited in place on click, saved with Enter or on leaving the field and cancelled with Esc.
"use client"

import { useCallback, useLayoutEffect, useRef, useState } from "react"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { cn } from "@/lib/utils"

/**
 * Text that turns into an input on click: Enter saves, Shift+Enter adds a line when `multiline`, Esc cancels.
 *
 * - `onCommit` runs only for a changed, non-empty value; `seen` is the value the editing began with, as `value` may change meanwhile
 * - `onDone` runs whenever editing ends, `startEditing` opens it in edit mode (new entries)
 */
export function EditableText({ value, label, multiline = false, startEditing = false, className, onCommit, onDone }: {
  value: string
  label: string
  multiline?: boolean
  startEditing?: boolean
  className?: string
  onCommit: (next: string, seen: string) => void
  onDone?: () => void
}) {
  const [editing, setEditing] = useState(startEditing)
  const [draft, setDraft] = useState(value)
  const [seen, setSeen] = useState(value)
  const textareaRef = useRef<HTMLTextAreaElement>(null)

  // `rows` alone would not grow with wrapped lines
  useLayoutEffect(() => {
    const textarea = textareaRef.current
    if (!textarea) return
    textarea.style.height = "auto"
    textarea.style.height = `${textarea.scrollHeight}px`
  }, [draft, editing])

  const stop = useCallback(() => {
    setEditing(false)
    onDone?.()
  }, [onDone])
  useEscapeLayer(stop, editing)

  const commit = () => {
    const next = draft.trim()
    if (next && next !== seen) onCommit(next, seen)
    stop()
  }

  if (!editing) {
    return (
      <button onClick={() => { setDraft(value); setSeen(value); setEditing(true) }} aria-label={`Edit ${label}`}
        className={cn("block w-full whitespace-pre-wrap rounded text-left", className)}>
        {value || <span className="text-ink-faint">Empty</span>}
      </button>
    )
  }

  return (
    <div className={className}>
      <textarea
        ref={textareaRef} autoFocus aria-label={label} value={draft} rows={1}
        onChange={(e) => setDraft(e.target.value)}
        onFocus={(e) => e.currentTarget.setSelectionRange(e.currentTarget.value.length, e.currentTarget.value.length)}
        onBlur={commit}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !(multiline && e.shiftKey)) { e.preventDefault(); commit() }
        }}
        className="block w-full resize-none overflow-hidden rounded bg-transparent outline-none ring-1 ring-divider focus:ring-divider-strong"
      />
    </div>
  )
}
