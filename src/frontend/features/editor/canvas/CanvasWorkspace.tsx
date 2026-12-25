// The scratch canvas of a tab, persisted from the last session, with its Save As dialog.
// - All tabs share one stored scratch: a tab writes it only while it holds a change of its own that is not stored yet,
//   and replays that change onto what other tabs stored meanwhile (the per-entity diff of `canvasDocument`). Where
//   both changed an entity this tab's version wins; inline canvases are merged entity by entity
// - Trap: Save As unmounts this canvas through `onCreated`, so what stays in the scratch is stored before that call
"use client"

import { useCallback, useEffect, useRef, useState } from "react"
import { createPortal } from "react-dom"
import { PenLine } from "lucide-react"
import { CanvasEditor } from "./CanvasEditor"
import {
  CANVAS_COLLECTIONS, diffEntities, emptyCanvasDoc, historyChanges, parseCanvasDoc, restoreHistory, serializeCanvasDoc,
  type CanvasDocument, type NestedCanvasAttachment,
} from "@/lib/domain/canvasDocument"
import { SaveAsModal } from "@/components/ui/SaveAsModal"
import { createDocument } from "@/lib/client"
import { useTabActive } from "@/contexts/TabContext"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { useEventListener } from "@/hooks/useEventListener"
import { useModeLabel } from "@/hooks/useModeLabel"
import { readStorage, writeStorage } from "@/lib/storage"

interface CanvasWorkspaceProps {
  /** The project the drawing is saved to, null = no project. */
  slug: string | null
  /** The drawing was saved as the document `path`. */
  onCreated: (path: string) => void
  onModeLabel?: (label: string) => void
}

const SCRATCH_STORAGE_KEY = "scratch-canvas-doc"

/** The canvas in a stored scratch text, null when the text is absent or no canvas. */
function parseScratch(text: string | null): CanvasDocument | null {
  if (!text?.trim()) return null
  try {
    return parseCanvasDoc(text)
  } catch {
    return null
  }
}

/** The scratch this tab starts with: the drawing and the stored text it came from. */
function loadScratch() {
  const text = readStorage(SCRATCH_STORAGE_KEY)
  return { doc: parseScratch(text) ?? emptyCanvasDoc(), text }
}

/** `target` with everything that changed from `before` to `after`; entities `target` holds differently than `before` stay. */
function replayChanges(target: CanvasDocument, before: CanvasDocument, after: CanvasDocument): CanvasDocument {
  const replayed = restoreHistory(target, historyChanges(before, after), "redo")
  // The viewport is no entity, so the diff does not carry it
  return before.viewport === after.viewport ? replayed : { ...replayed, viewport: after.viewport }
}

type CanvasEntity = CanvasDocument[(typeof CANVAS_COLLECTIONS)[number]][number]

function inlineCanvasOf(entity: CanvasEntity | null | undefined): CanvasDocument | undefined {
  return entity && "canvas" in entity ? entity.canvas : undefined
}

/** This tab's version of an entity, its inline canvas merged with the one another tab stored. */
function mergeEntity(stored: CanvasEntity | undefined, before: CanvasEntity | null, own: CanvasEntity): CanvasEntity {
  const storedCanvas = inlineCanvasOf(stored)
  const beforeCanvas = inlineCanvasOf(before)
  const ownCanvas = inlineCanvasOf(own)
  if (!storedCanvas || !beforeCanvas || !ownCanvas) return own
  return { ...(own as NestedCanvasAttachment), canvas: mergeOwnChanges(storedCanvas, beforeCanvas, ownCanvas) }
}

/** `stored` with this tab's changes from `before` to `own`, which win over what `stored` holds. */
function mergeOwnChanges(stored: CanvasDocument, before: CanvasDocument, own: CanvasDocument): CanvasDocument {
  const collections = CANVAS_COLLECTIONS.map((collection) => {
    const entities = new Map<string, CanvasEntity>(stored[collection].map((entity) => [entity.id, entity]))
    for (const change of diffEntities<CanvasEntity>(before[collection], own[collection])) {
      if (change.after) entities.set(change.id, mergeEntity(entities.get(change.id), change.before, change.after))
      else entities.delete(change.id)
    }
    return [collection, [...entities.values()]]
  })
  const merged: CanvasDocument = { ...stored, ...Object.fromEntries(collections) }
  // The viewport is no entity, so the diff does not carry it
  return before.viewport === own.viewport ? merged : { ...merged, viewport: own.viewport }
}

export function CanvasWorkspace({ slug, onCreated, onModeLabel }: CanvasWorkspaceProps) {
  const isActive = useTabActive()
  // Scratch canvas shown by default. It has no backing file until saved, so it
  // persists to localStorage on every change and survives unmounting.
  const [loaded] = useState(loadScratch)
  const [doc, setDoc] = useState(loaded.doc)
  // The drawing as last set, ahead of the next render: a store right before an unmount must not see an older one
  const drawingRef = useRef(loaded.doc)
  const setDrawing = useCallback((drawing: CanvasDocument) => {
    drawingRef.current = drawing
    setDoc(drawing)
  }, [])
  const lastSyncedRef = useRef(loaded) // last loaded from or written to storage by this tab
  const [saveOpen, setSaveOpen] = useState(false)

  // Debounced: serializing the doc and writing it is O(whole canvas) and localStorage is
  // synchronous, so doing it per stroke/pointermove stalls the drawing surface itself.
  const saveScratch = useCallback(() => {
    const doc = drawingRef.current
    const synced = lastSyncedRef.current
    if (doc === synced.doc) return
    const storedText = readStorage(SCRATCH_STORAGE_KEY)
    const otherTabDoc = storedText === synced.text ? null : parseScratch(storedText)
    const merged = otherTabDoc ? mergeOwnChanges(otherTabDoc, synced.doc, doc) : doc
    const serialized = serializeCanvasDoc(merged)
    writeStorage(SCRATCH_STORAGE_KEY, serialized)
    // `writeStorage` swallows quota errors: a refused change stays unsynced, so the next save retries it
    if (readStorage(SCRATCH_STORAGE_KEY) !== serialized) return
    lastSyncedRef.current = { doc: merged, text: serialized }
    if (merged !== doc) setDrawing(merged)
  }, [setDrawing])
  useEffect(() => {
    const t = setTimeout(saveScratch, 500)
    return () => clearTimeout(t)
  }, [doc, saveScratch])

  // Unmount skips the pending debounce, so flush the latest doc here.
  useEffect(() => saveScratch, [saveScratch])

  useModeLabel("new.canvas", true, onModeLabel)

  const { run: saveAs, pending: saving, error: saveError, setError: setSaveError } = useAsyncAction(async (name: string) => {
    const filename = name.endsWith(".canvas") ? name : `${name}.canvas`
    const saved = await createDocument(slug ?? "", filename, serializeCanvasDoc(doc))
    setSaveOpen(false)
    // What went into the named file leaves the scratch
    setDrawing(replayChanges(drawingRef.current, doc, emptyCanvasDoc()))
    saveScratch()
    onCreated(saved.path)
  }, "Could not save the canvas")

  const openSaveDialog = () => {
    setSaveError("")
    setSaveOpen(true)
  }

  // Alt+S opens the save-as dialog for the scratch canvas
  useEventListener("document", "keydown", (e) => {
    if (e.altKey && e.key === "s") {
      e.preventDefault()
      openSaveDialog()
    }
  }, { active: isActive })

  return (
    <div className="relative h-full">
      {/* The scratch canvas belongs to the open project (it is saved there too), so it offers that project's documents and architecture. */}
      <CanvasEditor doc={doc} onChange={setDrawing} slug={slug ?? undefined} />
      {/* In the body: the canvas lies under the sidebar, which would cover the dialog. Out of its tab's element it closes with the tab by itself */}
      {createPortal(
        <SaveAsModal
          open={saveOpen && isActive}
          onClose={() => setSaveOpen(false)}
          onSave={(name) => { if (!saving) void saveAs(name) }}
          error={saveError}
          title="Save Canvas"
          icon={PenLine}
        />,
        document.body,
      )}
    </div>
  )
}
