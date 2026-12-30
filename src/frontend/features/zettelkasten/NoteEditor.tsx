// Edits a note's whole file as text, its YAML header included. Unsaved text outlives the view until the page reloads.
// A save is refused when the note changed elsewhere meanwhile; the user can then save over that change.
"use client"

import { useEffect, useRef, useState } from "react"
import { withBlockBelow } from "@/components/content/markdown/insertBlock"
import { ErrorText } from "@/components/ui/ErrorText"
import { ConsoleEditor } from "@/features/editor/ConsoleEditor"
import { InsertVisual, loadDiagram } from "@/features/editor/InsertVisual"
import { ApiError, markZettelkastenNoteRead, storeZettelkastenPlot, zettelkastenNote } from "@/lib/client"
import { errorMessage, isModKey } from "@/lib/utils"
import type { ZettelkastenLibrary } from "./useZettelkasten"

interface Draft { text: string; replaced: string }

const drafts = new Map<string, Draft>()

export const hasDraft = (name: string): boolean => drafts.has(name)

// A deleted note's draft must go, else it opens in a later note of the same name
export const dropDraft = (name: string): void => void drafts.delete(name)

const BUTTON_CLASS = "rounded-md px-2.5 py-1 text-xs text-ink-muted hover:bg-hover hover:text-ink disabled:opacity-50"

export function NoteEditor({ name, library, onDone }: { name: string; library: ZettelkastenLibrary; onDone: () => void }) {
  const [draft, setDraft] = useState(() => drafts.get(name))
  const textRef = useRef<HTMLDivElement>(null)
  const [error, setError] = useState<string | null>(null)
  const [isSaving, setIsSaving] = useState(false)
  const [isConflict, setIsConflict] = useState(false)
  const [isInserting, setIsInserting] = useState(false)
  const isOpenRef = useRef(false)

  useEffect(() => {
    isOpenRef.current = true
    return () => { isOpenRef.current = false }
  }, [])

  useEffect(() => {
    if (drafts.has(name)) return
    let isGone = false
    const read = async () => {
      try {
        // Marking it as read changes the file too: first that, then the text a save is compared with
        await markZettelkastenNoteRead(name)
        const { source } = await zettelkastenNote(name)
        if (!isGone) setDraft({ text: source, replaced: source })
      } catch (cause) {
        if (!isGone) setError(errorMessage(cause, "Could not read the note"))
      }
    }
    void read()
    return () => { isGone = true }
  }, [name])

  const write = (text: string) => {
    if (!draft) return
    const next = { ...draft, text }
    drafts.set(name, next)
    setDraft(next)
  }
  const insertBelowCursor = (block: string) => {
    const { text } = drafts.get(name) ?? draft ?? { text: "" }
    write(withBlockBelow(text, textRef.current?.querySelector("textarea")?.selectionStart ?? 0, block))
  }
  // Not into a closed editor: that would bring back its dropped draft
  const insertLoaded = async (load: () => Promise<string>) => {
    setIsInserting(true)
    try {
      const block = await load()
      if (isOpenRef.current) insertBelowCursor(block)
    } finally {
      setIsInserting(false)
    }
  }
  const close = () => {
    isOpenRef.current = false
    drafts.delete(name)
    onDone()
  }
  const save = async ({ overwrites } = { overwrites: false }) => {
    if (!draft || isSaving || isInserting) return
    if (!overwrites && draft.text === draft.replaced) return close()
    setIsSaving(true)
    try {
      const replaced = overwrites ? (await zettelkastenNote(name)).source : draft.replaced
      await library.editNote(name, draft.text, replaced)
      close()
    } catch (cause) {
      setError(errorMessage(cause, "Could not save the note"))
      setIsConflict(cause instanceof ApiError && cause.code === "conflict")
      setIsSaving(false)
    }
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col"
      onKeyDown={(event) => {
        if (!isModKey(event) || event.key !== "s") return
        event.preventDefault()
        void save()
      }}>
      <div className="flex shrink-0 items-center justify-end gap-1 px-3 pb-2">
        <ErrorText className="min-w-0 flex-1 px-1">{error}</ErrorText>
        {draft && !isSaving && <InsertVisual projectSlug={null}
          onPlot={(path) => insertLoaded(() => storeZettelkastenPlot(path))}
          onDiagram={(path) => insertLoaded(() => loadDiagram(path))}
          onError={(cause) => setError(errorMessage(cause, "Could not insert"))}
        />}
        <button type="button" onClick={close} className={BUTTON_CLASS}>Cancel</button>
        {isConflict && <button type="button" onClick={() => void save({ overwrites: true })} disabled={isSaving || isInserting} className={BUTTON_CLASS}>Overwrite</button>}
        <button type="button" onClick={() => void save()} disabled={!draft || isSaving || isInserting} className={`${BUTTON_CLASS} bg-surface-elevated text-ink`}>Save</button>
      </div>
      {draft && <div ref={textRef} className="mx-3 mb-3 flex min-h-0 flex-1 flex-col overflow-hidden rounded-lg bg-paper [&_pre]:shadow-none!"><ConsoleEditor value={draft.text} onChange={write} language="markdown" label="Note text" placeholder="" readOnly={isSaving} /></div>}
    </div>
  )
}
