// The zettelkasten's notes and folders as the window shows them, and the changes the user makes to them.
// - The folder on disk reports no change, so what is shown is read again every few seconds while the page is visible, and right after a change
"use client"

import { useCallback, useState } from "react"
import { useUndoDelete } from "@/contexts/UndoDeleteContext"
import { usePolling } from "@/hooks/usePolling"
import { useStore } from "@/hooks/useStore"
import {
  createZettelkastenFolder, deleteZettelkastenFolder, deleteZettelkastenNote, editZettelkastenNote, moveZettelkastenNote, renameZettelkastenFolder,
  zettelkastenFolders, zettelkastenNotes, type ZettelkastenEntry,
} from "@/lib/client"
import { createStore } from "@/lib/store"
import { errorMessage } from "@/lib/utils"
import { dropDraft } from "./NoteEditor"

const REFRESH_MS = 10_000

const deleteKey = (name: string) => `zettelkasten:${name}`

/** What `read` last answered, read again while `isShown` and when `version` changes; `key` names what it reads. A failure keeps the earlier value of the same key. */
export function useRefreshed<T>(key: string, read: (signal: AbortSignal) => Promise<T>, isShown: boolean, version = 0): { value: T | undefined; error: string | null } {
  const [held, setHeld] = useState<{ key: string; value?: T; error: string | null }>({ key, error: null })
  usePolling(async (signal) => {
    try {
      const value = await read(signal)
      if (!signal.aborted) setHeld({ key, value, error: null })
    } catch (cause) {
      if (!signal.aborted) setHeld((earlier) => ({ ...(earlier.key === key ? earlier : {}), key, error: errorMessage(cause, "Could not read the zettelkasten") }))
    }
  }, { intervalMs: REFRESH_MS, active: isShown, refreshOnFocus: true, restartKey: `${version}:${key}` })
  return held.key === key ? { value: held.value, error: held.error } : { value: undefined, error: null }
}

/** The notes of one folder, "" for the unsorted ones. */
export interface NoteFolder {
  name: string
  notes: ZettelkastenEntry[]
}

export interface ZettelkastenLibrary {
  /** Every note, undefined until they were read. */
  notes: ZettelkastenEntry[] | undefined
  /** Those that match the search, undefined until it answered. */
  found: ZettelkastenEntry[] | undefined
  folders: string[]
  /** Raised by every change, to read again what is shown. */
  version: number
  /** Why reading or the last change failed. */
  error: string | null
  /** Each change answers whether it worked; a failure is in `error`. */
  createFolder: (name: string) => Promise<boolean>
  renameFolder: (name: string, to: string) => Promise<boolean>
  deleteFolder: (name: string) => Promise<boolean>
  moveNote: (name: string, folder: string) => Promise<boolean>
  /** Replaces the note's file; a failure is thrown, for the editor to show beside the text. */
  editNote: (name: string, source: string, replaced: string) => Promise<void>
  /** Deletes once the time to undo it is over. */
  deleteNote: (note: ZettelkastenEntry) => void
}

/** Counts the changes made here, so the overview and an open note show each other's at once. */
const changeCount = createStore(0)
const noteChange = () => changeCount.set(changeCount.get() + 1)

/** Every note and folder, and the notes that match `query`: all of them for "". Reads only while `isShown`. */
export function useZettelkasten(query: string, isShown: boolean): ZettelkastenLibrary {
  const version = useStore(changeCount)
  const [changeError, setChangeError] = useState<string | null>(null)
  const { schedule, pending } = useUndoDelete()
  const notes = useRefreshed("notes", (signal) => zettelkastenNotes("", signal), isShown, version)
  const matches = useRefreshed(`matches:${query}`, async (signal) => (query ? zettelkastenNotes(query, signal) : null), isShown, version)
  const folders = useRefreshed("folders", zettelkastenFolders, isShown, version)

  const change = useCallback(async (run: () => Promise<void>) => {
    try {
      await run()
      setChangeError(null)
      return true
    } catch (cause) {
      setChangeError(errorMessage(cause, "Could not change the zettelkasten"))
      return false
    } finally {
      noteChange()
    }
  }, [])

  const isKept = ({ name }: ZettelkastenEntry) => !pending(deleteKey(name))
  const kept = notes.value?.filter(isKept)
  return {
    notes: kept,
    found: query ? matches.value?.filter(isKept) : kept,
    folders: folders.value ?? [],
    version,
    error: changeError ?? notes.error ?? matches.error ?? folders.error,
    createFolder: (name) => change(() => createZettelkastenFolder(name)),
    renameFolder: (name, to) => change(() => renameZettelkastenFolder(name, to)),
    deleteFolder: (name) => change(() => deleteZettelkastenFolder(name)),
    moveNote: (name, folder) => change(() => moveZettelkastenNote(name, folder)),
    editNote: async (name, source, replaced) => {
      await editZettelkastenNote(name, source, replaced)
      noteChange()
    },
    deleteNote: ({ name, title }) => schedule(deleteKey(name), title, async () => {
      await deleteZettelkastenNote(name)
      dropDraft(name)
      noteChange()
    }),
  }
}

/** `notes` by folder: the unsorted ones first when there are any, then every folder of `folders` by name. */
export function byFolder(notes: readonly ZettelkastenEntry[], folders: readonly string[]): NoteFolder[] {
  // A folder made since `folders` was read already has notes
  const names = [...new Set([...folders, ...notes.map(({ folder }) => folder)])].filter(Boolean).sort((a, b) => a.localeCompare(b))
  const unsorted = notes.filter(({ folder }) => folder === "")
  return [
    ...(unsorted.length > 0 ? [{ name: "", notes: unsorted }] : []),
    ...names.map((name) => ({ name, notes: notes.filter(({ folder }) => folder === name) })),
  ]
}
