// Creates and edits a canvas's text notes; typing on the bare canvas starts one at the pointer.
"use client"

import { useCallback, useRef, useState, type KeyboardEvent as ReactKeyboardEvent } from "react"
import { TEXT_DEFAULT_HEIGHT, TEXT_DEFAULT_WIDTH, canvasEntityId, type CanvasDocument } from "@/lib/domain/canvasDocument"
import { isEditableTarget, isModKey } from "@/lib/utils"

const TEXT_DEFAULT_SIZE = 28 // font size in canvas units

interface CanvasTextNotesOptions {
  liveRef: { readonly current: { doc: CanvasDocument } }
  snapshot: () => void
  snapshotUnlessOpen: () => void
  applyChange: (next: CanvasDocument) => void
  endGesture: () => void
  penColor: string
  pointAtCenter: (width: number, aspect: number) => { cx: number; cy: number }
  /** False for a canvas nested in this one, whose key presses bubble up here too. */
  isOwnTarget: (target: EventTarget | null) => boolean
}

export function useCanvasTextNotes({ liveRef, snapshot, snapshotUnlessOpen, applyChange, endGesture, penColor, pointAtCenter, isOwnTarget }: CanvasTextNotesOptions) {
  const pointerPointRef = useRef<[number, number] | null>(null)
  const newTextIds = useRef(new Set<string>())
  const [autoFocusId, setAutoFocusId] = useState<string | null>(null)
  const [editingTextId, setEditingTextId] = useState<string | null>(null)

  const addText = useCallback((x: number, y: number, text: string) => {
    const id = canvasEntityId()
    newTextIds.current.add(id)
    const cur = liveRef.current.doc
    // The gesture stays open until the note blurs, so that its text undoes together with its creation
    snapshot()
    applyChange({ ...cur, texts: [...cur.texts, { id, x, y, width: TEXT_DEFAULT_WIDTH, height: TEXT_DEFAULT_HEIGHT, text, color: penColor, size: TEXT_DEFAULT_SIZE }] })
    setAutoFocusId(id)
    setEditingTextId(id)
  }, [liveRef, penColor, snapshot, applyChange])

  const startEditing = useCallback((id: string) => {
    setEditingTextId(id)
    setAutoFocusId(id)
  }, [])

  // A sentence is one undo step; a paste or an undo may have ended the gesture mid-edit
  const editText = useCallback((id: string, text: string) => {
    snapshotUnlessOpen()
    const cur = liveRef.current.doc
    applyChange({ ...cur, texts: cur.texts.map((t) => t.id === id ? { ...t, text } : t) })
  }, [liveRef, snapshotUnlessOpen, applyChange])

  const focusText = useCallback((id: string, textarea: HTMLTextAreaElement) => {
    const isNewNote = newTextIds.current.delete(id)
    // The key press that created the note already wrote its first letter
    if (isNewNote) textarea.setSelectionRange(textarea.value.length, textarea.value.length)
    // A note removed while focused never blurred, so its gesture ends here
    else endGesture()
    setAutoFocusId((cur) => cur === id ? null : cur)
  }, [endGesture])

  /** Removes a note left blank. */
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
    // One printable character starts a note; Space stays the tab picker's and the pan's
    if (isModKey(e) || e.altKey || e.nativeEvent.isComposing || Array.from(e.key).length !== 1 || e.key.trim() === "") return
    if (!isOwnTarget(e.target) || isEditableTarget(e.target, { includeSelect: true })) return

    e.preventDefault()
    const centered = pointAtCenter(TEXT_DEFAULT_WIDTH, TEXT_DEFAULT_HEIGHT / TEXT_DEFAULT_WIDTH)
    const [x, y] = pointerPointRef.current ?? [centered.cx, centered.cy]
    addText(x, y, e.key)
  }, [addText, pointAtCenter, isOwnTarget])

  return { pointerPointRef, autoFocusId, editingTextId, startEditing, editText, focusText, blurText, handleCanvasKeyDown }
}
