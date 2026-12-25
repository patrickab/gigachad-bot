// Creates and edits a canvas's text notes.
// - `useCanvasHistory` alone knows whether a note's undo step is still open: a paste or an undo may end it mid-edit
// - Key presses on a nested canvas bubble to its host too, `isOwnTarget` keeps the host from adding a note as well
"use client"

import { useCallback, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from "react"
import { TEXT_DEFAULT_HEIGHT, TEXT_DEFAULT_WIDTH, canvasEntityId, type CanvasDocument } from "@/lib/domain/canvasDocument"
import { isEditableTarget, isModKey } from "@/lib/utils"

const TEXT_DEFAULT_SIZE = 28 // canvas units — font size for new text notes

interface CanvasTextNotesOptions {
  liveRef: { readonly current: { doc: CanvasDocument } }
  snapshot: () => void
  snapshotUnlessOpen: () => void
  applyChange: (next: CanvasDocument) => void
  endGesture: () => void
  /** Ink colour a new note is written in. */
  penColor: string
  pointAtCenter: (width: number, aspect: number) => { cx: number; cy: number }
  /** Whether a key press on this target belongs to this canvas, not to one nested in it. */
  isOwnTarget: (target: EventTarget | null) => boolean
}

/**
 * Text notes: typing on the bare canvas starts one at the pointer. Notes render as Markdown when
 * unfocused; Enter switches from source to formatted content, clicking the rendered note reopens its textarea.
 */
export function useCanvasTextNotes({ liveRef, snapshot, snapshotUnlessOpen, applyChange, endGesture, penColor, pointAtCenter, isOwnTarget }: CanvasTextNotesOptions) {
  const pointerPointRef = useRef<[number, number] | null>(null)
  const newTextIds = useRef(new Set<string>())
  const [autoFocusId, setAutoFocusId] = useState<string | null>(null)
  const [editingTextId, setEditingTextId] = useState<string | null>(null)

  const addText = useCallback((x: number, y: number, text: string) => {
    const id = canvasEntityId()
    newTextIds.current.add(id)
    const cur = liveRef.current.doc
    // The gesture stays open until the note blurs, so what is typed into it undoes together with its creation.
    snapshot()
    applyChange({ ...cur, texts: [...cur.texts, { id, x, y, width: TEXT_DEFAULT_WIDTH, height: TEXT_DEFAULT_HEIGHT, text, color: penColor, size: TEXT_DEFAULT_SIZE }] })
    setAutoFocusId(id)
    setEditingTextId(id)
  }, [liveRef, penColor, snapshot, applyChange])

  const startEditing = useCallback((id: string) => {
    setEditingTextId(id)
    setAutoFocusId(id)
  }, [])

  // Typing stays in the open gesture, so a sentence is one undo step, not one per keystroke.
  const editText = useCallback((id: string, text: string) => {
    snapshotUnlessOpen()
    const cur = liveRef.current.doc
    applyChange({ ...cur, texts: cur.texts.map((t) => t.id === id ? { ...t, text } : t) })
  }, [liveRef, snapshotUnlessOpen, applyChange])

  const focusText = useCallback((id: string, textarea: HTMLTextAreaElement) => {
    const isNewNote = newTextIds.current.delete(id)
    // The key press that created the note already wrote its first letter: typing goes on behind it.
    if (isNewNote) textarea.setSelectionRange(textarea.value.length, textarea.value.length)
    // A new note's typing joins its creation. A note removed while focused never blurred, so its gesture ends here.
    else endGesture()
    setAutoFocusId((cur) => cur === id ? null : cur)
  }, [endGesture])

  // Removes a text note if its content is blank — called on blur so an
  // untouched or fully-cleared box doesn't linger as an empty artifact.
  const blurText = useCallback((id: string) => {
    setEditingTextId(null)
    const cur = liveRef.current.doc
    const item = cur.texts.find((t) => t.id === id)
    if (item && item.text.trim() === "") {
      applyChange({ ...cur, texts: cur.texts.filter((t) => t.id !== id) })
    }
    endGesture()
  }, [liveRef, applyChange, endGesture])

  const handleCanvasKeyDown = useCallback((e: ReactKeyboardEvent<HTMLDivElement>) => {
    // Only a single printable, non-blank character starts a note (named keys like "Enter" are longer). Space stays the tab picker's and the pan's.
    if (isModKey(e) || e.altKey || e.nativeEvent.isComposing || Array.from(e.key).length !== 1 || e.key.trim() === "") return
    // Only the bare canvas surface should turn typing into a new text note.
    // Any nested editable (architecture diagram fields, modals, contenteditable) keeps its keystrokes.
    if (!isOwnTarget(e.target) || isEditableTarget(e.target, { includeSelect: true })) return

    e.preventDefault()
    const centered = pointAtCenter(TEXT_DEFAULT_WIDTH, TEXT_DEFAULT_HEIGHT / TEXT_DEFAULT_WIDTH)
    const [x, y] = pointerPointRef.current ?? [centered.cx, centered.cy]
    addText(x, y, e.key)
  }, [addText, pointAtCenter, isOwnTarget])

  return { pointerPointRef, autoFocusId, editingTextId, startEditing, editText, focusText, blurText, handleCanvasKeyDown }
}
