// Best-effort `localStorage` access: reads, writes and removals never throw (server render, blocked or full storage).
// - Settings are registered in `lib/settings/` (per user, per device), not as keys here
// - `readStorageOrMemory`/`writeStorageOrMemory`: a value `localStorage` refuses (over quota) stays in memory for this
//   tab and wins over the older stored one, so state the user is editing (composer drafts and chips) never snaps back
// - An unsaved edit of a file is kept per editor and path until that editor forgets it
// - `removeStorageUnder`: drops a prefix's keys but the kept ones, to bound caches that would otherwise fill the quota

/** `localStorage.getItem(key)`, null when storage is unavailable. */
export function readStorage(key: string): string | null {
  try {
    return localStorage.getItem(key)
  } catch {
    return null
  }
}

/** `localStorage.setItem(key, value)`, silently skipped when storage is unavailable or full. */
export function writeStorage(key: string, value: string): void {
  try {
    localStorage.setItem(key, value)
  } catch {
    // Unavailable or over quota
  }
}

/** `localStorage.removeItem(key)`, silently skipped when storage is unavailable. */
export function removeStorage(key: string): void {
  try {
    localStorage.removeItem(key)
  } catch {
    // Unavailable
  }
}

/** Remove every `localStorage` key starting with `prefix` except `keptKeys`. */
export function removeStorageUnder(prefix: string, keptKeys: ReadonlySet<string>): void {
  try {
    const keys = Array.from({ length: localStorage.length }, (_, index) => localStorage.key(index))
    for (const key of keys) if (key?.startsWith(prefix) && !keptKeys.has(key)) localStorage.removeItem(key)
  } catch {
    // Unavailable
  }
}

/** Values `localStorage` refused, by key; this tab reads them instead of the older stored value. */
const unsavedValues = new Map<string, string>()

/** The value under `key`: the one this tab could not store, else the stored one. */
export function readStorageOrMemory(key: string): string | null {
  return unsavedValues.get(key) ?? readStorage(key)
}

/** Store `value` under `key` (null removes it); kept in memory for this tab when `localStorage` refuses it. */
export function writeStorageOrMemory(key: string, value: string | null): void {
  if (value === null) removeStorage(key)
  else writeStorage(key, value)
  // `writeStorage` swallows quota errors: a value is stored iff reading it back returns it
  const isStored = readStorage(key) === value
  if (isStored || value === null) unsavedValues.delete(key)
  else unsavedValues.set(key, value)
}

/** An unsaved edit of a file and the stored text it began from. */
export interface UnsavedEdit { base: string; text: string }

/** The editors that keep unsaved edits, each under its own keys. */
export type UnsavedEditor = "mobile-source" | "file-canvas"

export function readUnsavedEdit(editor: UnsavedEditor, path: string): UnsavedEdit | null {
  const stored = readStorageOrMemory(`${editor}:${path}`)
  return stored === null ? null : JSON.parse(stored) as UnsavedEdit
}

/** Keep `edit` as the unsaved one of `path`, null forgets it. */
export function storeUnsavedEdit(editor: UnsavedEditor, path: string, edit: UnsavedEdit | null): void {
  writeStorageOrMemory(`${editor}:${path}`, edit && JSON.stringify(edit))
}
