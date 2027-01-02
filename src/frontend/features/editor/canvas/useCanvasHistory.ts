// Undo and redo of one canvas or annotated PDF, one step per local gesture. `useTravelOnceSaved` takes a step only
// once the text its removed windows hold unsaved is stored.
"use client"

import { useCallback, useLayoutEffect, useRef, useState } from "react"
import { historyChanges, restoreHistory, type CanvasDocument } from "@/lib/domain/canvasDocument"
import { saveIfAnyOpen } from "@/features/editor/openDocuments"

const HISTORY_LIMIT = 50

type HistoryDirection = "undo" | "redo"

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

  /** The step `direction` would take now and the document it would leave, null without one. */
  const nextStep = useCallback((direction: HistoryDirection) => {
    const stack = direction === "undo" ? undoStack : redoStack
    const entry = stack[stack.length - 1]
    if (!entry?.after) return null
    return { entry, restored: restoreHistory(liveRef.current.doc, historyChanges(entry.before, entry.after), direction) }
  }, [undoStack, redoStack])

  const travel = useCallback((direction: HistoryDirection): boolean => {
    const step = nextStep(direction)
    if (!step) return false
    const { entry, restored } = step
    gestureRef.current = null
    if (restored !== liveRef.current.doc) applyChange(restored)
    if (direction === "undo") {
      setUndoStack((stack) => stack.slice(0, -1))
      setRedoStack((stack) => [...stack, entry])
    } else {
      setRedoStack((stack) => stack.slice(0, -1))
      setUndoStack((stack) => [...stack, entry].slice(-HISTORY_LIMIT))
    }
    return true
  }, [nextStep, applyChange])

  const undo = useCallback(() => travel("undo"), [travel])
  const redo = useCallback(() => travel("redo"), [travel])

  return { liveRef, applyChange, applyOutsideChange, commit, snapshot, snapshotUnlessOpen, snapshotOnce, endGesture, nextStep, undo, redo, canUndo: undoStack.length > 0, canRedo: redoStack.length > 0 }
}

/**
 * A function that undoes or redoes a step of `history` once the open editors of the attachment windows it removes are
 * saved, at once without one. The step is not taken when a save is refused, whose editor shows why, or when meanwhile
 * the history moved on, went away or was asked to travel again. `onTravelled` runs after a step taken.
 */
export function useTravelOnceSaved(history: ReturnType<typeof useCanvasHistory>, onTravelled: () => void) {
  const latestHistory = useRef<typeof history | null>(null)
  useLayoutEffect(() => {
    latestHistory.current = history
    return () => { latestHistory.current = null }
  })
  const lastRequest = useRef(0)

  return async (direction: HistoryDirection) => {
    const step = history.nextStep(direction)
    if (!step) return
    const request = ++lastRequest.current
    const keptIds = new Set(step.restored.attachments.map(({ id }) => id))
    const removedIds = history.liveRef.current.doc.attachments.map(({ id }) => id).filter((id) => !keptIds.has(id))
    const saving = saveIfAnyOpen(removedIds)
    if (saving) {
      const isSaved = await saving
      const hasMovedOn = request !== lastRequest.current || latestHistory.current?.nextStep(direction)?.entry !== step.entry
      if (!isSaved || hasMovedOn) return
    }
    if (latestHistory.current?.[direction]()) onTravelled()
  }
}
