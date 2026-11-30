import { useEffect, useRef, useState, type KeyboardEvent } from "react"
import { cn } from "@/lib/utils"

interface InlineTextProps {
  value: string
  /** Accessible name of the field and of its editor, e.g. "Title"; shown faint in place of an empty value. */
  label: string
  /** A textarea: Enter confirms, Shift+Enter inserts a newline. Otherwise a one-line input. */
  multiline?: boolean
  /** Starts in the editor, focused (a rename, an add row). */
  startEditing?: boolean
  /** Saves the confirmed text: true ends editing, false keeps the editor open with the typed text. */
  onSave: (value: string) => Promise<boolean>
  /** Called whenever editing ends: saved, cancelled, or confirmed unchanged. */
  onDone?: () => void
  className?: string
}

const TEXT_CLASS = "min-w-0 rounded px-1 text-xs"
const FOCUS_CLASS = "focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"

/** Text edited in place: a click or Enter opens the editor, Enter or leaving saves, Esc cancels. */
export function InlineText({ value, label, multiline, startEditing, onSave, onDone, className }: InlineTextProps) {
  const [isEditing, setIsEditing] = useState(Boolean(startEditing))
  const [draft, setDraft] = useState(value)
  const [isSaving, setIsSaving] = useState(false)
  const editor = useRef<HTMLInputElement & HTMLTextAreaElement>(null)

  useEffect(() => {
    if (isEditing) editor.current?.focus()
  }, [isEditing])

  const open = () => {
    setDraft(value)
    setIsEditing(true)
  }

  const close = () => {
    setIsEditing(false)
    onDone?.()
  }

  const confirm = async () => {
    if (isSaving || !isEditing) return
    if (draft === value) return close()
    setIsSaving(true)
    const isSaved = await onSave(draft)
    setIsSaving(false)
    if (isSaved) close()
  }

  const handleEditorKey = (event: KeyboardEvent) => {
    if (event.key === "Escape") {
      event.preventDefault()
      event.stopPropagation()
      if (!isSaving) close()
      return
    }
    const isNewline = multiline && event.shiftKey
    if (event.key !== "Enter" || isNewline) return
    event.preventDefault()
    void confirm()
  }

  if (!isEditing) {
    const isEmpty = value === ""
    return <span role="button" tabIndex={0} aria-label={label} onClick={open}
      onKeyDown={(event) => {
        if (event.key !== "Enter") return
        event.preventDefault()
        open()
      }}
      className={cn(TEXT_CLASS, FOCUS_CLASS, "cursor-text", multiline && "whitespace-pre-wrap", isEmpty ? "text-ink-faint" : "text-ink-muted", className)}>
      {isEmpty ? label : value}
    </span>
  }

  const Editor = multiline ? "textarea" : "input"
  return <Editor ref={editor} aria-label={label} value={draft} readOnly={isSaving} aria-busy={isSaving}
    rows={multiline ? Math.max(draft.split("\n").length, 1) : undefined}
    onChange={(event) => setDraft(event.target.value)}
    onKeyDown={handleEditorKey}
    onBlur={() => { void confirm() }}
    className={cn(TEXT_CLASS, "w-full resize-none bg-surface-elevated text-ink outline-none ring-1 ring-ink-muted/40 transition-[box-shadow,opacity] duration-160 focus:ring-ink-muted/70 aria-busy:opacity-60 motion-reduce:transition-none", className)}
  />
}
