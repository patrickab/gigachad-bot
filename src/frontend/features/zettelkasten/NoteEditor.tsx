// A note's whole file as text, its YAML header included, saved by the button or Ctrl/Cmd+S.
// - Unsaved text outlives the view until the page reloads: closing the window or opening another note loses nothing
// - Deleting the note drops its unsaved text (`dropDraft`), which else would open in a later note of the same name
// - A save names the file it was made from, so it is refused when an agent or another editor changed the note meanwhile;
//   the user can then save over that change
"use client"

import { useEffect, useState } from "react"
import { ErrorText } from "@/components/ui/ErrorText"
import { ConsoleEditor } from "@/features/editor/ConsoleEditor"
import { ApiError, markZettelkastenNoteRead, zettelkastenNote } from "@/lib/client"
import { errorMessage, isModKey } from "@/lib/utils"
import type { ZettelkastenLibrary } from "./useZettelkasten"

interface Draft { text: string; replaced: string }

const drafts = new Map<string, Draft>()

export const hasDraft = (name: string): boolean => drafts.has(name)

export const dropDraft = (name: string): void => void drafts.delete(name)

const BUTTON_CLASS = "rounded-md px-2.5 py-1 text-xs text-ink-muted hover:bg-hover hover:text-ink disabled:opacity-50 focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"

export function NoteEditor({ name, library, onDone }: { name: string; library: ZettelkastenLibrary; onDone: () => void }) {
  const [draft, setDraft] = useState(() => drafts.get(name))
  const [error, setError] = useState<string | null>(null)
  const [isSaving, setIsSaving] = useState(false)
  const [isConflict, setIsConflict] = useState(false)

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
  const close = () => {
    drafts.delete(name)
    onDone()
  }
  const save = async ({ overwrites } = { overwrites: false }) => {
    if (!draft || isSaving) return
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
        <button type="button" onClick={close} className={BUTTON_CLASS}>Cancel</button>
        {isConflict && <button type="button" onClick={() => void save({ overwrites: true })} disabled={isSaving} className={BUTTON_CLASS}>Overwrite</button>}
        <button type="button" onClick={() => void save()} disabled={!draft || isSaving} className={`${BUTTON_CLASS} bg-surface-elevated text-ink`}>Save</button>
      </div>
      {draft && <div className="mx-3 mb-3 flex min-h-0 flex-1 flex-col overflow-hidden rounded-lg bg-paper [&_pre]:shadow-none!"><ConsoleEditor value={draft.text} onChange={write} language="markdown" label="Note text" placeholder="" readOnly={isSaving} /></div>}
    </div>
  )
}
