// Loads, edits, saves and follows one file the backend serves, through a codec for its text.
"use client"

import { useCallback, useEffect, useEffectEvent, useLayoutEffect, useRef, useState } from "react"
import { useFollowFiles } from "@/hooks/useFollowFiles"
import { ApiError, loadFileViewerText, syncCursorReady } from "@/lib/client"
import { isDiskPath } from "@/lib/paths"

export type FileLoadFailure = "failed" | "binary" | "forbidden" | "missing"

/** Stored text to and from the edited value. Pass a module constant, the hook's callbacks depend on it. */
export interface DocumentCodec<T> {
  parse: (text: string) => T
  serialize: (value: T) => string
}

export const TEXT_CODEC: DocumentCodec<string> = { parse: (text) => text, serialize: (text) => text }

const UNREAD_FILE_MESSAGE = "The file could not be read, so nothing was saved"

interface RootFileDocumentOptions<T> {
  path: string
  codec: DocumentCodec<T>
  /**
   * Store `text`, made from the stored text `base`, and answer what was stored when that differs.
   * Reject with an `ApiError` of status 409 when the two cannot be merged: the next save then replaces the text that refused this one.
   * A file that is gone is written anew only by a second `persist` the user asked for, after the first was refused, and never with `onReplaced`.
   */
  write: (text: string, base: string) => Promise<string | void>
  /** A 404 starts a blank document instead of failing with "missing". */
  blankWhenMissing: boolean
  /** A new `path` is the same document renamed: it stays as it is and is not read again. Otherwise it is another file. */
  followsRename?: boolean
  /** The text the caller just read of the file, which is then not read again on mount. Only with `followsRename`. */
  initialText?: string
  /** Re-read the stored text after each save, for stores that normalize what they keep. */
  readBackAfterSave?: boolean
  /** Called with a text the file got from elsewhere and the last loaded or saved value it replaces, also while an unsaved edit keeps it from being shown. */
  onFollowed?: (incoming: T, path: string, replaced: T | null) => void
  /** Let the stored text win over an edit it refuses: it is shown, the save resolves and this gets the dropped edit. Without it a refused edit stays unsaved and its save rejects. */
  onReplaced?: (dropped: T, stored: T) => void
}

/** Whether a write failed because the file was deleted or moved on disk, so that saving would bring it back. */
export function isFileGone(error: unknown): error is ApiError {
  return error instanceof ApiError && error.code === "file_gone"
}

/** The refusal `gone` for a user whose next save writes the file anew. */
export function offeringToWriteAnew(gone: ApiError): ApiError {
  return new ApiError(`${gone.message} Save again to write it anew.`, gone.status, gone.code)
}

/** Whether a write failed because the store holds text it cannot merge with the written one. */
export function isRefusedOverStored(error: unknown): boolean {
  return error instanceof ApiError && error.status === 409 && !isFileGone(error)
}

/** Why a failed read of a file could not load it. */
export function loadFailureOf(error: unknown): FileLoadFailure {
  if (!(error instanceof ApiError)) return "failed"
  if (error.status === 403) return "forbidden"
  if (error.status === 404) return "missing"
  if (error.status === 415) return "binary"
  return "failed"
}

/** What is known of one file, its unsaved edit included. */
class FileSession<T> {
  edit: { value: T } | null = null
  /** As last read or written. */
  saved: { value: T | null; text: string } = { value: null, text: "" }
  /** The stored text the shown value was made from, null until the file was read. */
  diskText: string | null = null
  loadError: FileLoadFailure | null = null
  /** The last save the user asked for was refused because the file is gone. */
  isToldGone = false
  /** The stored text each waiting save was made from. */
  readonly queuedBases = new Set<{ text: string | null }>()
  private queue: Promise<void> = Promise.resolve()

  constructor(public path: string) {}

  get value(): T | null {
    return this.edit ? this.edit.value : this.saved.value
  }

  get hasUnsavedEdit(): boolean {
    return this.edit !== null && this.edit.value !== this.saved.value
  }

  /** Run `task` once every earlier read and save has finished. */
  enqueue(task: () => Promise<void>): Promise<void> {
    const run = this.queue.then(task)
    this.queue = run.catch(() => {})
    return run
  }

  setEdit(value: T, base = this.diskText): void {
    this.edit = { value }
    this.diskText = base
  }

  /** An earlier save wrote `text` over `base`: the waiting saves made from `base` hold it too. */
  moveQueuedBases(base: string, text: string): void {
    for (const queued of this.queuedBases) {
      if (queued.text === base) queued.text = text
    }
  }

  dropEdit(): void {
    this.edit = null
  }

  setToldGone(isToldGone: boolean): void {
    this.isToldGone = isToldGone
  }

  setLoadError(loadError: FileLoadFailure | null): void {
    this.loadError = loadError
  }

  setSaved(value: T, text: string, diskText = text): void {
    this.saved = { value, text }
    this.diskText = diskText
    this.setLoadError(null)
  }

  showLoaded(value: T, text: string, diskText = text): void {
    this.dropEdit()
    this.setSaved(value, text, diskText)
  }

  moveTo(path: string): void {
    this.path = path
  }
}

interface ShownFile<T> {
  path: string
  session: FileSession<T>
  /** Every file shown so far, so that one shown again still has its unsaved edit. */
  sessions: FileSession<T>[]
  value: T | null
  loadError: FileLoadFailure | null
}

/** A session of a file whose stored `text` was already read. */
function readSession<T>(path: string, codec: DocumentCodec<T>, text: string): FileSession<T> {
  const session = new FileSession<T>(path)
  const value = codec.parse(text)
  session.setSaved(value, codec.serialize(value), text)
  return session
}

function shownFile<T>(path: string, earlier: FileSession<T>[]): ShownFile<T> {
  const known = earlier.find((session) => session.path === path)
  const session = known ?? new FileSession<T>(path)
  return { path, session, sessions: known ? earlier : [...earlier, session], value: session.value, loadError: session.loadError }
}

/**
 * Load, edit and save one file the backend serves, and follow the changes others make to it.
 *
 * - `value` is null until the file was read. An unsaved edit is never replaced by a read
 * - While `loadError` is set, and before the first read, every save rejects and writes nothing. `reload` and the next change of the file try again.
 *   Once the file was read, `saveFromNeovim` still saves, as Neovim names the base itself
 * - Another `path` loads that file. An unsaved edit stays with its own file and is back when its path is
 */
export function useRootFileDocument<T>({ path, codec, write, blankWhenMissing, followsRename = false, initialText, readBackAfterSave = false, onFollowed, onReplaced }: RootFileDocumentOptions<T>) {
  const [shown, setShown] = useState<ShownFile<T>>(() => shownFile(path, initialText === undefined ? [] : [readSession(path, codec, initialText)]))
  if (shown.path !== path) setShown(followsRename ? { ...shown, path } : shownFile(path, shown.sessions))
  const { session } = shown

  /** Show what `session` holds now, unless another file took its place. */
  const show = useCallback(() => setShown((current) => {
    const isShown = current.session !== session || (current.value === session.value && current.loadError === session.loadError)
    return isShown ? current : { ...current, value: session.value, loadError: session.loadError }
  }), [session])

  const latest = useRef({ session, onFollowed, write })
  useLayoutEffect(() => { latest.current = { session, onFollowed, write } })

  /** Report a text `session` got from elsewhere, unless another file took its place. */
  const reportFollowed = useCallback((incoming: T) => {
    if (latest.current.session === session) latest.current.onFollowed?.(incoming, path, session.saved.value)
  }, [session, path])

  const takeRead = useCallback((text: string) => {
    const incoming = codec.parse(text)
    const isFollowed = session.diskText !== null && session.diskText !== text
    if (isFollowed) reportFollowed(incoming)
    if (session.hasUnsavedEdit) session.setLoadError(null)
    else session.showLoaded(incoming, codec.serialize(incoming), text)
    show()
  }, [session, codec, show, reportFollowed])

  const takeReadFailure = useCallback((failure: FileLoadFailure) => {
    if (session.hasUnsavedEdit) return
    if (failure === "missing" && blankWhenMissing) {
      const blank = codec.parse("")
      session.showLoaded(blank, codec.serialize(blank), "")
    } else session.setLoadError(failure)
    show()
  }, [session, codec, blankWhenMissing, show])

  /** Read the file again. Never rejects. */
  const reload = useCallback(() => session.enqueue(async () => {
    try {
      // After the change feed holds its head, so a change racing this read still arrives as an event
      await syncCursorReady()
      const text = await loadFileViewerText(path)
      if (session.path === path) takeRead(text)
    } catch (error) {
      if (session.path === path) takeReadFailure(loadFailureOf(error))
    }
  }), [session, path, takeRead, takeReadFailure])

  /** Take what the file holds now like a followed change, without waiting for its event. Never rejects. */
  const refresh = useCallback(() => session.enqueue(async () => {
    try {
      const text = await loadFileViewerText(path)
      const isKnown = text === session.diskText && session.loadError === null
      if (session.path === path && !isKnown) takeRead(text)
    } catch (error) {
      const failure = loadFailureOf(error)
      // A disk file is missing for a moment while it is replaced, and reported again once it is there
      const isBeingReplaced = failure === "missing" && isDiskPath(path)
      if (session.path === path && !isBeingReplaced) takeReadFailure(failure)
    }
  }), [session, path, takeRead, takeReadFailure])
  useFollowFiles([path], (changed) => { if (changed === path) void refresh() })

  const openPath = useEffectEvent(() => {
    session.moveTo(path)
    if (!followsRename || session.diskText === null) void reload()
  })
  useEffect(() => { openPath() }, [session, path])

  const setValue = useCallback((next: T) => {
    session.setEdit(next)
    show()
  }, [session, show])

  /** Bring back an unsaved edit of an earlier visit, made from `base` rather than from the text just read. */
  const restoreEdit = useCallback((edited: T, base: string) => {
    session.setEdit(edited, base)
    show()
  }, [session, show])

  /** Go on as if the unsaved edit had been made from what the file holds now, so the next save replaces that text and nothing newer. */
  const rebaseOnStored = useCallback(async () => {
    const stored = await loadFileViewerText(path)
    const value = codec.parse(stored)
    reportFollowed(value)
    session.setSaved(value, stored)
    show()
  }, [session, path, codec, show, reportFollowed])

  /** Show the stored text in place of the unsaved edit, which goes to `report`. Rejects and keeps the edit when it cannot be read. */
  const yieldToStored = useCallback(async (report: (dropped: T, stored: T) => void) => {
    const text = await loadFileViewerText(path)
    const stored = codec.parse(text)
    const dropped = session.hasUnsavedEdit ? session.value : null
    reportFollowed(stored)
    session.showLoaded(stored, codec.serialize(stored), text)
    show()
    if (dropped !== null) report(dropped, stored)
  }, [session, path, codec, show, reportFollowed])

  const persistNow = useCallback(async (next: T, text: string, base: string) => {
    // A save that waited while the file was renamed goes to the new path
    const writeNow = latest.current.session === session ? latest.current.write : write
    let answered: string | void
    try {
      answered = await writeNow(text, base)
    } catch (error) {
      if (isRefusedOverStored(error) && onReplaced) return yieldToStored(onReplaced)
      // When the refusing text cannot be read either, the old base stays and the next save is refused again
      if (isRefusedOverStored(error)) await rebaseOnStored().catch(() => {})
      throw error
    }
    session.moveQueuedBases(base, text)
    session.setSaved(next, text)
    const stored = readBackAfterSave ? await loadFileViewerText(path).catch(() => text) : answered ?? text
    if (stored !== text) {
      const parsed = codec.parse(stored)
      // Text typed meanwhile was made from `text`, which stays its base, so the next save merges it with `stored`
      if (session.hasUnsavedEdit) session.setSaved(parsed, stored, text)
      else session.showLoaded(parsed, stored)
    }
    show()
  }, [session, write, path, codec, readBackAfterSave, show, rebaseOnStored, yieldToStored, onReplaced])

  /** The value as last loaded or saved, null before the first load. */
  const saved = useCallback(() => session.saved.value, [session])

  /** Whether the file lacks an edit, also one the view has not rendered yet. */
  const hasUnsavedEdit = useCallback(() => session.hasUnsavedEdit, [session])

  const queueSave = useCallback((produce: (saved: T | null) => T | null, baseOf: () => string | null) => session.enqueue(async () => {
    const next = produce(session.saved.value)
    if (next === null) return
    const base = baseOf()
    if (session.loadError !== null || base === null) throw new Error(UNREAD_FILE_MESSAGE)
    await persistNow(next, codec.serialize(next), base)
  }), [session, codec, persistNow])

  /** Save what `produce` returns for the value as last loaded or saved, null saves nothing. It is called once every earlier read and save has finished. */
  const persistFrom = useCallback((produce: (saved: T | null) => T | null) => queueSave(produce, () => session.diskText), [session, queueSave])

  /** Save `next`. `isAutomatic`, for a save the user did not ask for, skips text equal to the last loaded or saved one and never brings back a file that is gone. */
  const persist = useCallback((next: T, isAutomatic = false) => {
    // Taken now: a read still waiting before this save brings text that `next` does not hold
    const base = { text: session.diskText }
    session.queuedBases.add(base)
    // Taken now as well: a save already waiting when another is refused was not asked for with that knowledge
    const mayWriteAnew = !isAutomatic && session.isToldGone
    if (!isAutomatic) session.setToldGone(false)
    const produce = () => isAutomatic && codec.serialize(next) === session.saved.text ? null : next
    const save = queueSave(produce, () => base.text).catch((error: unknown) => {
      if (!isFileGone(error) || isAutomatic || onReplaced) throw error
      if (mayWriteAnew) return queueSave(produce, () => "")
      session.setToldGone(true)
      throw offeringToWriteAnew(error)
    })
    return save.finally(() => session.queuedBases.delete(base))
  }, [session, codec, queueSave, onReplaced])

  /** Save `text`, which Neovim made from the stored text `base`, show what was stored unless `setValue` ran meanwhile, and return it. */
  const saveFromNeovim = useCallback(async (text: string, base: string) => {
    session.dropEdit()
    const next = codec.parse(text)
    await session.enqueue(async () => {
      if (session.diskText === null) throw new Error(UNREAD_FILE_MESSAGE)
      await persistNow(next, codec.serialize(next), base)
    })
    return session.saved.text
  }, [session, codec, persistNow])

  return { value: shown.value, loadError: shown.loadError, reload, refresh, setValue, restoreEdit, persist, persistFrom, saved, hasUnsavedEdit, saveFromNeovim }
}
