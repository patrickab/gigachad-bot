// The zettelkasten's notes and folders as the window shows them, and the changes the user makes to them.
// Polled: the folder on disk reports no change.
"use client"

import { useUndoDelete } from "@/contexts/UndoDeleteContext"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { useRefreshed } from "@/hooks/useRefreshed"
import { useStore } from "@/hooks/useStore"
import {
  createZettelkastenFolder, deleteZettelkastenFolder, deleteZettelkastenNote, editZettelkastenNote, moveZettelkastenNote, renameZettelkastenFolder,
  zettelkastenFolders, zettelkastenNotes, type ZettelkastenEntry,
} from "@/lib/client"
import { createStore } from "@/lib/store"
import { dropDraft } from "./NoteEditor"

const REFRESH_MS = 10_000

const deleteKey = (name: string) => `zettelkasten:${name}`

/** `useRefreshed` at the zettelkasten's pace: reads while `isShown`, at once when `version` changes. */
export function useZettelkastenRead<T>(key: string, read: (signal: AbortSignal) => Promise<T>, isShown: boolean, version: number) {
  return useRefreshed(key, read, { intervalMs: REFRESH_MS, active: isShown, version, refreshOnFocus: true, fallback: "Could not read the zettelkasten" })
}

export interface NoteFolder {
  /** "" for the unsorted notes. */
  name: string
  notes: ZettelkastenEntry[]
}

export interface ZettelkastenLibrary {
  notes: ZettelkastenEntry[] | undefined
  /** The notes that match the search. */
  found: ZettelkastenEntry[] | undefined
  folders: string[]
  /** Raised by every change. */
  version: number
  error: string | null
  /** Each change answers whether it worked; a failure is in `error`. One asked for while another of the same folder or note runs is not made. */
  createFolder: (name: string) => Promise<boolean>
  renameFolder: (name: string, to: string) => Promise<boolean>
  deleteFolder: (name: string) => Promise<boolean>
  moveNote: (name: string, folder: string) => Promise<boolean>
  /** Unlike the other changes, throws a failure. */
  editNote: (name: string, source: string, replaced: string) => Promise<void>
  /** Deletes once the time to undo it is over. */
  deleteNote: (note: ZettelkastenEntry) => void
}

/** Counts the changes made here, so the overview and an open note show each other's at once. */
const changeCount = createStore(0)
const noteChange = () => changeCount.set(changeCount.get() + 1)

/** The folders and notes with a change under way. */
const changing = new Set<string>()

async function makeChange(target: string, act: () => Promise<void>): Promise<void> {
  changing.add(target)
  try {
    await act()
  } finally {
    changing.delete(target)
    noteChange()
  }
}

/** `query` "" matches every note. Reads only while `isShown`. */
export function useZettelkasten(query: string, isShown: boolean): ZettelkastenLibrary {
  const version = useStore(changeCount)
  const { run, error: changeError } = useAsyncAction(makeChange, "Could not change the zettelkasten")
  const { schedule, pending } = useUndoDelete()
  const notes = useZettelkastenRead("notes", (signal) => zettelkastenNotes("", signal), isShown, version)
  const matches = useZettelkastenRead(`matches:${query}`, async (signal) => (query ? zettelkastenNotes(query, signal) : null), isShown, version)
  const folders = useZettelkastenRead("folders", zettelkastenFolders, isShown, version)

  const change = async (target: string, act: () => Promise<void>) => !changing.has(target) && run(target, act)

  const isKept = ({ name }: ZettelkastenEntry) => !pending(deleteKey(name))
  const kept = notes.value?.filter(isKept)
  return {
    notes: kept,
    found: query ? matches.value?.filter(isKept) : kept,
    folders: folders.value ?? [],
    version,
    error: changeError || (notes.error ?? matches.error ?? folders.error),
    createFolder: (name) => change(`folder:${name}`, () => createZettelkastenFolder(name)),
    renameFolder: (name, to) => change(`folder:${name}`, () => renameZettelkastenFolder(name, to)),
    deleteFolder: (name) => change(`folder:${name}`, () => deleteZettelkastenFolder(name)),
    moveNote: (name, folder) => change(`note:${name}`, () => moveZettelkastenNote(name, folder)),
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

/** The unsorted notes first when there are any, then the folders by name. */
export function byFolder(notes: readonly ZettelkastenEntry[], folders: readonly string[]): NoteFolder[] {
  // A folder made since `folders` was read already has notes
  const names = [...new Set([...folders, ...notes.map(({ folder }) => folder)])].filter(Boolean).sort((a, b) => a.localeCompare(b))
  const unsorted = notes.filter(({ folder }) => folder === "")
  return [
    ...(unsorted.length > 0 ? [{ name: "", notes: unsorted }] : []),
    ...names.map((name) => ({ name, notes: notes.filter(({ folder }) => folder === name) })),
  ]
}
