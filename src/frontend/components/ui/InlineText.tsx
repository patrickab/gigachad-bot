// Text edited in place, for titles and markdown texts anywhere in the app.
import { useEffect, useRef, useState, type FocusEvent, type KeyboardEvent, type MouseEvent, type ReactNode } from "react"
import { handleListKey } from "@gigachad/chat-ui"
import { cn } from "@/lib/utils"

interface InlineTextProps {
  value: string
  /** Accessible name of the field and of its editor, e.g. "Title"; shown faint in place of an empty value. */
  label: string
  /** Shift+Enter breaks the line. */
  multiline?: boolean
  /** Draws a non-empty value while it is not edited. Links, buttons and toggles in it keep their own click. */
  renderValue?: (value: string) => ReactNode
  startEditing?: boolean
  /** Runs when the user opens the editor, not for `startEditing`. */
  onOpen?: () => void
  /** Adds a "Reason" input under the editor. */
  withReason?: boolean
  /** Runs for a changed text: true ends editing, false keeps the editor open with it. `reason` is "" without one. */
  onSave: (value: string, reason: string) => Promise<boolean>
  /** Runs whenever editing ends: saved, cancelled or left unchanged. */
  onDone?: () => void
  className?: string
}

const TEXT_CLASS = "min-w-0 rounded px-1 text-xs"
const EDITOR_CLASS = "w-full resize-none bg-surface-elevated text-ink outline-none ring-1 ring-divider transition-[box-shadow,opacity] focus:ring-divider-strong aria-busy:opacity-60 motion-reduce:transition-none"

/** Text edited in place: a click or Enter opens the editor, Enter or leaving saves, Esc cancels. */
export function InlineText({ value, label, multiline, renderValue, startEditing, onOpen, withReason, onSave, onDone, className }: InlineTextProps) {
  const [isEditing, setIsEditing] = useState(Boolean(startEditing))
  const [draft, setDraft] = useState(value)
  // `value` can change under an open editor: leaving that untouched must not save the older text over the newer
  const [openedValue, setOpenedValue] = useState(value)
  const [reason, setReason] = useState("")
  const [isSaving, setIsSaving] = useState(false)
  const editor = useRef<HTMLInputElement & HTMLTextAreaElement>(null)
  const reasonEditor = useRef<HTMLInputElement>(null)

  useEffect(() => {
    if (isEditing) editor.current?.focus()
  }, [isEditing])

  const open = () => {
    setDraft(value)
    setOpenedValue(value)
    setReason("")
    setIsEditing(true)
    onOpen?.()
  }

  const close = () => {
    setIsEditing(false)
    onDone?.()
  }

  const confirm = async () => {
    if (isSaving || !isEditing) return
    if (draft === openedValue) return close()
    setIsSaving(true)
    const isSaved = await onSave(draft, reason)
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
    if (event.key !== "Enter") return
    // SAFETY: a multiline editor is a textarea
    if (isNewline) return void handleListKey(event as KeyboardEvent<HTMLTextAreaElement>)
    event.preventDefault()
    void confirm()
  }

  const handleBlur = (event: FocusEvent) => {
    const focusTarget = event.relatedTarget
    const isFocusInEditor = focusTarget === editor.current || focusTarget === reasonEditor.current
    if (focusTarget !== null && isFocusInEditor) return
    void confirm()
  }

  if (!isEditing) {
    const isEmpty = value === ""
    if (renderValue && !isEmpty) {
      const openFromText = (event: MouseEvent) => {
        if ((event.target as Element).closest("a, button, summary, [role=button]:not([data-inline-text])") || window.getSelection()?.isCollapsed === false) return
        open()
      }
      return <div role="button" data-inline-text tabIndex={0} aria-label={label} onClick={openFromText}
        onKeyDown={(event) => {
          if (event.key !== "Enter" || event.target !== event.currentTarget) return
          event.preventDefault()
          open()
        }}
        className={cn(TEXT_CLASS, "cursor-text text-ink-muted", className)}>{renderValue(value)}</div>
    }
    return <span role="button" tabIndex={0} aria-label={label} onClick={open}
      onKeyDown={(event) => {
        if (event.key !== "Enter") return
        event.preventDefault()
        open()
      }}
      className={cn(TEXT_CLASS, "cursor-text", multiline && "whitespace-pre-wrap", isEmpty ? "text-ink-faint" : "text-ink-muted", className)}>
      {isEmpty ? label : value}
    </span>
  }

  const Editor = multiline ? "textarea" : "input"
  const valueEditor = <Editor ref={editor} aria-label={label} value={draft} readOnly={isSaving} aria-busy={isSaving}
    rows={multiline ? Math.max(draft.split("\n").length, 1) : undefined}
    onChange={(event) => setDraft(event.target.value)}
    onKeyDown={handleEditorKey}
    onBlur={handleBlur}
    className={cn(TEXT_CLASS, EDITOR_CLASS, className)}
  />
  if (!withReason) return valueEditor

  const handleReasonKey = (event: KeyboardEvent) => {
    if (event.key !== "Enter") return handleEditorKey(event)
    event.preventDefault()
    void confirm()
  }

  return <div className="flex flex-col gap-1">
    {valueEditor}
    <input ref={reasonEditor} aria-label="Reason" placeholder="Reason" value={reason} readOnly={isSaving} aria-busy={isSaving}
      onChange={(event) => setReason(event.target.value)}
      onKeyDown={handleReasonKey}
      onBlur={handleBlur}
      className={cn(TEXT_CLASS, EDITOR_CLASS, "placeholder:text-ink-faint", className)}
    />
  </div>
}
