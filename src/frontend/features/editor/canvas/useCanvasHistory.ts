// Undo and redo of one canvas or annotated PDF, one step per local gesture.
"use client"

import { useCallback, useLayoutEffect, useRef, useState } from "react"
import { historyChanges, restoreHistory, type CanvasDocument } from "@/lib/domain/canvasDocument"

const HISTORY_LIMIT = 50

interface CanvasHistoryEntry {
  before: CanvasDocument
  after: CanvasDocument | null // null until the gesture's first write
}

/**
 * `start` with everything that changed from `written`, the gesture's latest write, to `live`.
 * An entity the gesture also edits takes over only the changed fields, so its own edit stays undoable.
 */
function withOutsideChanges(start: CanvasDocument, written: CanvasDocument, live: CanvasDocument): CanvasDocument {
  const outsideChanges = historyChanges(written, live).map((change) => {
    const startEntity = start[change.collection].find((entity) => entity.id === change.id)
    if (!startEntity) return change
    if (!change.before || !change.after) return { ...change, before: startEntity }
    const writtenFields = new Map<string, unknown>(Object.entries(change.before))
    const changedFields = Object.entries(change.after).filter(([field, value]) => value !== writtenFields.get(field))
    return { ...change, before: startEntity, after: { ...startEntity, ...Object.fromEntries(changedFields) } }
  })
  return restoreHistory(start, outsideChanges, "redo")
}

/**
 * Every local write of the document goes through here. Undo and redo replay only the gesture's own changes,
 * so what others changed stays, and return whether there was a step to take.
 */
export function useCanvasHistory(doc: CanvasDocument, onChange: (doc: CanvasDocument) => void) {
  const liveRef = useRef({ doc, onChange })
  useLayoutEffect(() => { liveRef.current = { doc, onChange } })

  const [undoStack, setUndoStack] = useState<CanvasHistoryEntry[]>([])
  const [redoStack, setRedoStack] = useState<CanvasHistoryEntry[]>([])
  const gestureRef = useRef<CanvasHistoryEntry | null>(null)

  // `before` is read here, not in a setState updater: those run when liveRef already holds the changed document
  const snapshot = useCallback(() => {
    gestureRef.current = { before: liveRef.current.doc, after: null }
    setRedoStack([])
  }, [])

  /** For a write that continues a gesture which may have ended meanwhile, like typing. */
  const snapshotUnlessOpen = useCallback(() => {
    if (!gestureRef.current) snapshot()
  }, [snapshot])

  // `liveRef` follows at once: a second write can land before React renders, like a stroke dropped on another canvas
  const applyChange = useCallback((next: CanvasDocument) => {
    const gesture = gestureRef.current
    if (gesture) {
      if (!gesture.after) setUndoStack((stack) => [...stack, gesture].slice(-HISTORY_LIMIT))
      else if (liveRef.current.doc !== gesture.after) gesture.before = withOutsideChanges(gesture.before, gesture.after, liveRef.current.doc)
      gesture.after = next
    }
    liveRef.current.doc = next
    liveRef.current.onChange(next)
  }, [])

  /** For a write no gesture made, like following a renamed file: it enters no undo step. */
  const applyOutsideChange = useCallback((next: CanvasDocument) => {
    const gesture = gestureRef.current
    // A written gesture takes it over at its next write, one still unwritten has to do so now
    if (gesture && !gesture.after) gesture.before = withOutsideChanges(gesture.before, liveRef.current.doc, next)
    liveRef.current.doc = next
    liveRef.current.onChange(next)
  }, [])

  /** A write that is an undo step of its own. */
  const commit = useCallback((next: CanvasDocument) => {
    snapshot()
    applyChange(next)
    gestureRef.current = null
  }, [snapshot, applyChange])

  // For drags, called only by moves that change something: a click or an eraser over empty space leaves no dead step
  const gestureSnapped = useRef(false)
  const snapshotOnce = useCallback(() => {
    if (gestureSnapped.current) return
    gestureSnapped.current = true
    snapshot()
  }, [snapshot])

  const endGesture = useCallback(() => {
    gestureRef.current = null
    gestureSnapped.current = false
  }, [])

  const travel = useCallback((direction: "undo" | "redo"): boolean => {
    const stack = direction === "undo" ? undoStack : redoStack
    const entry = stack[stack.length - 1]
    if (!entry?.after) return false
    gestureRef.current = null
    const current = liveRef.current.doc
    const restored = restoreHistory(current, historyChanges(entry.before, entry.after), direction)
    if (restored !== current) applyChange(restored)
    if (direction === "undo") {
      setUndoStack((stack) => stack.slice(0, -1))
      setRedoStack((stack) => [...stack, entry])
    } else {
      setRedoStack((stack) => stack.slice(0, -1))
      setUndoStack((stack) => [...stack, entry].slice(-HISTORY_LIMIT))
    }
    return true
  }, [undoStack, redoStack, applyChange])

  const undo = useCallback(() => travel("undo"), [travel])
  const redo = useCallback(() => travel("redo"), [travel])

  return { liveRef, applyChange, applyOutsideChange, commit, snapshot, snapshotUnlessOpen, snapshotOnce, endGesture, undo, redo, canUndo: undoStack.length > 0, canRedo: redoStack.length > 0 }
}
