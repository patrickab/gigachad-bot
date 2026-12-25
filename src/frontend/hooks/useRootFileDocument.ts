// Load, edit, save and follow one file the backend serves, through a codec for its text.
// - Saves are chained; any load failure but a tolerated 404 leaves the value null, so a blank never overwrites the file
// - An edit no save has stored yet is never replaced, also when it was made while a save or a read ran
// - A refused save (409) hands the refusing text to `onFollowed`, and a later save replaces it: an editor that saves
//   by itself must merge it first or wait for the user
"use client"

import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react"
import { useFollowFiles } from "@/hooks/useFollowFiles"
import { ApiError, loadFileViewerText, syncCursorReady } from "@/lib/client"
import { isDiskPath } from "@/lib/paths"

export type FileLoadFailure = "failed" | "binary" | "forbidden" | "missing"

/** Stored text to and from the edited value. Pass a module constant, the hook's callbacks depend on it. */
export interface DocumentCodec<T> {
  parse: (text: string) => T
  serialize: (value: T) => string
}

/** Plain text documents edit the stored text itself. */
export const TEXT_CODEC: DocumentCodec<string> = { parse: (text) => text, serialize: (text) => text }

interface RootFileDocumentOptions<T> {
  path: string
  codec: DocumentCodec<T>
  /**
   * Write `text` to its store, answering what was stored when the store may have merged it with changes made elsewhere.
   * `base` is the stored text the edit was made from, undefined when unknown. A store that got it refuses text it cannot
   * merge with an `ApiError` of status 409: the edit stays, and the next save is made over the text that refused it.
   */
  write: (text: string, base?: string) => Promise<string | void>
  /** A 404 starts a blank document (an editor creating it on save) instead of failing with "missing". */
  blankWhenMissing: boolean
  /** Re-read the stored text after each save, for stores that normalize what they keep. */
  readBackAfterSave?: boolean
  onSaved?: (text: string) => void
  /** Called with the text of a followed change, or of one that refused a save, whatever the state of the edit, and the value it replaces (as last loaded or saved), for editors that merge it themselves. */
  onFollowed?: (text: string, path: string, replaced: T | null) => void
}

/** Whether a write failed because the store holds text it cannot merge with the written one. */
export function isRefusedOverStored(error: unknown): boolean {
  return error instanceof ApiError && error.status === 409
}

/** Why a failed read of a file could not load it. */
export function loadFailureOf(error: unknown): FileLoadFailure {
  if (!(error instanceof ApiError)) return "failed"
  if (error.status === 403) return "forbidden"
  if (error.status === 404) return "missing"
  if (error.status === 415) return "binary"
  return "failed"
}

/**
 * Load, edit and save one file the backend serves, as `codec` reads its text.
 *
 * - Saves are chained so an earlier slow write can never resolve after, and clobber, a newer one, and a followed change is read behind them, so the echo of an own write is recognised
 * - Follows the file (`useFollowFiles`): a change of `path` replaces the value unless it holds an unsaved edit
 * - The caller starts the first load, `reload()` in an effect. One that calls `setValue` is mounted once per path: an edit belongs to the file it was made in
 * - Any failure of the first load except a tolerated 404 leaves `value` null, so nothing can save a blank document over the stored file
 * - While `loadError` is set the caller must not save: `value` may be older than what the file holds now
 */
export function useRootFileDocument<T>({ path, codec, write, blankWhenMissing, readBackAfterSave = false, onSaved, onFollowed }: RootFileDocumentOptions<T>) {
  const [value, setValueState] = useState<T | null>(null)
  const [loadedPath, setLoadedPath] = useState<string | null>(null)
  const [loadError, setLoadError] = useState<FileLoadFailure | null>(null)
  // The last `setValue`, null when the shown value came from the file. A ref, so a change arriving before the next commit still sees it.
  const editRef = useRef<{ value: T } | null>(null)
  const savedRef = useRef<{ value: T | null; text: string }>({ value: null, text: "" })
  // The file's text the shown value was made from: as last read or written, which a codec may have normalized in `savedRef`.
  const diskTextRef = useRef<string | null>(null)
  // The bases of `persist` calls still queued: each moves along when an earlier save writes over that same text
  const queuedBases = useRef(new Set<{ text: string | null }>())

  const hasUnsavedEdit = useCallback(() => editRef.current !== null && editRef.current.value !== savedRef.current.value, [])
  const showStored = useCallback((stored: T | null) => {
    editRef.current = null
    setValueState(stored)
  }, [])

  const apply = useCallback((text: string) => {
    const loaded = codec.parse(text)
    setLoadError(null)
    showStored(loaded)
    setLoadedPath(path)
    savedRef.current = { value: loaded, text: codec.serialize(loaded) }
    diskTextRef.current = text
  }, [path, codec, showStored])

  const showReadFailure = useCallback((error: unknown) => {
    if (hasUnsavedEdit()) return
    const failure = loadFailureOf(error)
    if (failure === "missing" && blankWhenMissing) return apply("")
    // Unknown now, so the next followed change is applied whatever its text
    diskTextRef.current = null
    setLoadError(failure)
  }, [blankWhenMissing, apply, hasUnsavedEdit])

  const reload = useCallback(async () => {
    try {
      // After the change feed holds its head, so a change racing this read still arrives as an event.
      await syncCursorReady()
      const text = await loadFileViewerText(path)
      if (!hasUnsavedEdit()) apply(text)
    } catch (error) {
      showReadFailure(error)
    }
  }, [path, apply, hasUnsavedEdit, showReadFailure])

  const setValue = useCallback((next: T) => {
    editRef.current = { value: next }
    setValueState(next)
  }, [])

  /** Bring back an unsaved edit of an earlier visit, made from `base` rather than from the text just read. */
  const restoreEdit = useCallback((edited: T, base: string) => {
    setValue(edited)
    diskTextRef.current = base
  }, [setValue])

  // Saves and followed reads run one at a time: a read after a write sees the text that write recorded, so its echo is ignored.
  const saveChain = useRef(Promise.resolve())

  // A read still running when the path changes must not land on the new document.
  const pathRef = useRef(path)
  useEffect(() => { pathRef.current = path }, [path])
  const applyFollowed = (text: string) => {
    try {
      apply(text)
    } catch {
      // An editor that merges changes itself goes on without this one; any other would save its older value over it
      if (onFollowed) return
      diskTextRef.current = text
      setLoadError("failed")
    }
  }
  const follow = (changed: string) => {
    saveChain.current = saveChain.current.then(() => loadFileViewerText(changed)).then((text) => {
      if (changed !== pathRef.current || text === diskTextRef.current) return
      onFollowed?.(text, changed, savedRef.current.value)
      if (!hasUnsavedEdit()) applyFollowed(text)
    }).catch((error) => {
      // A disk file missing mid-write is normal, the write that completes it reports again. A stored change reports once.
      if (!isDiskPath(changed) && changed === pathRef.current) showReadFailure(error)
    })
    return saveChain.current
  }
  useFollowFiles([path], (changed) => { void follow(changed) })
  // A ref, so `refresh` stays the same function while the caller passes a fresh `onFollowed` each render
  const latestFollow = useRef(follow)
  useLayoutEffect(() => { latestFollow.current = follow })
  /** Take what the file holds now like a followed change, without waiting for its event. Never rejects. */
  const refresh = useCallback(() => latestFollow.current(path), [path])

  const latestOnFollowed = useRef(onFollowed)
  useLayoutEffect(() => { latestOnFollowed.current = onFollowed })

  /** Go on as if the unsaved edit had been made from what the file holds now, so the next save replaces that text and nothing newer. */
  const rebaseOnStored = useCallback(async () => {
    const stored = await loadFileViewerText(path).catch(() => null)
    if (stored === null) return
    const parsed = codec.parse(stored)
    // The followed read of this change will find nothing new
    latestOnFollowed.current?.(stored, path, savedRef.current.value)
    savedRef.current = { value: parsed, text: stored }
    diskTextRef.current = stored
  }, [path, codec])

  const persistNow = useCallback(async (next: T, text: string, base: string | undefined) => {
    let answered: string | void
    try {
      answered = await write(text, base)
    } catch (error) {
      if (isRefusedOverStored(error)) await rebaseOnStored()
      throw error
    }
    for (const queued of queuedBases.current) {
      if (queued.text === base) queued.text = text
    }
    savedRef.current = { value: next, text }
    diskTextRef.current = text
    const stored = readBackAfterSave ? await loadFileViewerText(path).catch(() => text) : answered ?? text
    if (stored !== text) {
      const parsed = codec.parse(stored)
      // Text typed meanwhile was made from `text`, which stays its base, so the next save merges it with `stored`
      if (!hasUnsavedEdit()) {
        showStored(parsed)
        diskTextRef.current = stored
      }
      savedRef.current = { value: parsed, text: stored }
    }
    onSaved?.(text)
  }, [write, path, codec, readBackAfterSave, onSaved, hasUnsavedEdit, showStored, rebaseOnStored])

  /** The value as last loaded or saved, null before the first load. */
  const saved = useCallback(() => savedRef.current.value, [])

  const queueSave = useCallback((produce: (saved: T | null) => T | null, baseOf: () => string | null) => {
    const run = saveChain.current.then(async () => {
      const next = produce(saved())
      if (next !== null) await persistNow(next, codec.serialize(next), baseOf() ?? undefined)
    })
    saveChain.current = run.catch(() => {})
    return run
  }, [codec, persistNow, saved])

  /**
   * Queue a save of what `produce` returns once every earlier save and followed read has finished, null saves nothing.
   * `produce` gets the value as last loaded or saved, which a value changing outside React state needs to be judged against.
   * It runs then, so the save's base is the stored text of that moment.
   */
  const persistFrom = useCallback((produce: (saved: T | null) => T | null) => queueSave(produce, () => diskTextRef.current), [queueSave])

  /** Queue a save of `next`; `onlyIfChanged` skips text equal to the last loaded or saved one. */
  const persist = useCallback((next: T, onlyIfChanged = false) => {
    // Taken now: a followed read still queued before this save may replace it, but not in the text the caller holds.
    // Only this editor's own writes move it, the caller's text holds those.
    const base = { text: diskTextRef.current }
    queuedBases.current.add(base)
    const produce = () => onlyIfChanged && codec.serialize(next) === savedRef.current.text ? null : next
    return queueSave(produce, () => base.text).finally(() => queuedBases.current.delete(base))
  }, [codec, queueSave])

  /** Neovim owns the text while it runs: persist `text` over `base`, the stored text it names, then show what was stored, unless `setValue` ran meanwhile, and return it. */
  const saveFromNeovim = useCallback(async (text: string, base: string) => {
    editRef.current = null
    const next = codec.parse(text)
    await queueSave(() => next, () => base)
    if (!hasUnsavedEdit()) showStored(savedRef.current.value)
    return savedRef.current.text
  }, [codec, queueSave, hasUnsavedEdit, showStored])

  return { value, loadedPath, loadError, reload, refresh, setValue, restoreEdit, persist, persistFrom, saved, saveFromNeovim }
}
