// A text file edited in place at phone width: a plain text field with line wrapping, saved by its button.
// - Follows the file on disk while the user has no unsaved edit; an edit is never overwritten by a change from elsewhere, it
//   says so and offers the file's version
// - A save names the text the edit began from: changes in other lines are merged. One in the same lines refuses it with a
//   message, then a further save keeps the user's text and discarding takes the file's
// - An unsaved edit is kept per file on the device with the version it began from: leaving the view, going back or a
//   closed page loses nothing, and coming back restores it
"use client"

import { useEffect, useRef, useState } from "react"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { ErrorText } from "@/components/ui/ErrorText"
import { TEXT_CODEC, useRootFileDocument, type FileLoadFailure } from "@/hooks/useRootFileDocument"
import { ApiError, writeRootFile } from "@/lib/client"
import { readStorageOrMemory, writeStorageOrMemory } from "@/lib/storage"
import { describeError } from "@/lib/utils"
import { EmptyNote, PRIMARY_BUTTON, QUIET_BUTTON } from "../ui"

const LOAD_MESSAGES: Record<FileLoadFailure, string> = {
  failed: "Could not load the file",
  binary: "This file has no text",
  forbidden: "This file lies outside the mounted folders",
  missing: "This file no longer exists",
}

/** An unsaved edit and the file's text it began from. */
interface UnsavedEdit { base: string; text: string }

const editKey = (path: string) => `mobile-source:${path}`

function readEdit(path: string): UnsavedEdit | null {
  const stored = readStorageOrMemory(editKey(path))
  return stored === null ? null : JSON.parse(stored) as UnsavedEdit
}

function storeEdit(path: string, edit: UnsavedEdit | null) {
  writeStorageOrMemory(editKey(path), edit && JSON.stringify(edit))
}

export function SourceEditor({ path }: { path: string }) {
  const [isEdited, setEdited] = useState(false)
  const [hasChangedOnDisk, setChangedOnDisk] = useState(false)
  const [isSaving, setSaving] = useState(false)
  const [isRereading, setRereading] = useState(false)
  const [saveError, setSaveError] = useState<string | null>(null)
  const { value, setValue, restoreEdit, reload, persist, saved, loadError } = useRootFileDocument({
    path, codec: TEXT_CODEC, blankWhenMissing: false,
    write: (text, base) => writeRootFile(path, text, base),
    onFollowed: () => { if (isEdited) setChangedOnDisk(true) },
  })
  useEffect(() => { void reload() }, [reload])
  // With the file's first text, whichever read brings it: after a failed one that is a followed change
  const isRestored = useRef(false)
  useEffect(() => {
    const stored = saved()
    if (isRestored.current || value === null || stored === null) return
    isRestored.current = true
    const edit = readEdit(path)
    if (!edit) return
    // The file already holds the edit: kept, it would come back over a later change
    if (edit.text === stored) return storeEdit(path, null)
    restoreEdit(edit.text, edit.base)
    // eslint-disable-next-line react-hooks/set-state-in-effect -- the restore writes the document's edit, which must follow the commit of its first text
    setEdited(true)
    setChangedOnDisk(edit.base !== stored)
  }, [path, value, saved, restoreEdit])

  // Also over a value read before: saving it could replace what the file holds now
  if (loadError) return <EmptyNote>{LOAD_MESSAGES[loadError]}</EmptyNote>
  if (value === null) return <LoadingPlaceholder />

  /** Take the file's version; typing waits for it, an edit made meanwhile would keep the older one. */
  const reread = () => {
    setRereading(true)
    void reload().finally(() => setRereading(false))
  }
  const change = (text: string) => {
    const stored = saved() ?? ""
    setValue(text)
    setEdited(text !== stored)
    if (text !== stored) {
      // A restored edit keeps the version it began from: the file may have changed since
      storeEdit(path, { base: readEdit(path)?.base ?? stored, text })
      return
    }
    storeEdit(path, null)
    if (hasChangedOnDisk) {
      setChangedOnDisk(false)
      reread()
    }
  }
  const save = async () => {
    setSaving(true)
    setSaveError(null)
    try {
      await persist(value)
      storeEdit(path, null)
      setEdited(false)
      setChangedOnDisk(false)
    } catch (reason) {
      setSaveError(describeError(reason))
      // The message says what a further save does, the note would contradict it
      if (reason instanceof ApiError && reason.status === 409) setChangedOnDisk(false)
    } finally {
      setSaving(false)
    }
  }
  const discard = () => {
    storeEdit(path, null)
    setSaveError(null)
    setEdited(false)
    setChangedOnDisk(false)
    setValue(saved() ?? value)
    reread()
  }
  return (
    <div className="flex h-full min-h-0 flex-col">
      <textarea aria-label="Source" value={value} readOnly={isSaving || isRereading} onChange={(event) => change(event.target.value)} spellCheck={false} autoCapitalize="off" autoCorrect="off"
        className="min-h-0 w-full flex-1 resize-none bg-transparent px-4 py-3 font-mono text-base leading-6 text-ink outline-none" />
      {(isEdited || saveError) && (
        <div className="flex shrink-0 flex-col gap-2 border-t border-divider bg-surface px-3 py-2">
          <ErrorText>{saveError}</ErrorText>
          {hasChangedOnDisk && <p role="status" className="px-1 text-xs text-warning">The file changed on disk since you began. Saving merges your edit into that version.</p>}
          <div className="flex gap-2">
            <button type="button" disabled={isSaving} onClick={discard} className={QUIET_BUTTON}>Discard</button>
            <button type="button" disabled={isSaving} onClick={() => void save()} className={`${PRIMARY_BUTTON} flex-1`}>{isSaving ? "Saving…" : "Save"}</button>
          </div>
        </div>
      )}
    </div>
  )
}
