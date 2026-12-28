// `localStorage` access that never throws on a server render or with blocked or full storage.
// Settings are registered in `lib/settings/`, not as keys here.

export function readStorage(key: string): string | null {
  try {
    return localStorage.getItem(key)
  } catch {
    return null
  }
}

/** Store `value`; false when storage is unavailable or full. */
export function writeStorage(key: string, value: string): boolean {
  try {
    localStorage.setItem(key, value)
    return true
  } catch {
    return false
  }
}

export function removeStorage(key: string): void {
  try {
    localStorage.removeItem(key)
  } catch {
    // Unavailable
  }
}

export function removeStorageUnder(prefix: string, keptKeys: ReadonlySet<string>): void {
  try {
    const keys = Array.from({ length: localStorage.length }, (_, index) => localStorage.key(index))
    for (const key of keys) if (key?.startsWith(prefix) && !keptKeys.has(key)) localStorage.removeItem(key)
  } catch {
    // Unavailable
  }
}

const unsavedValues = new Map<string, string>()

/** The value under `key`: the one this tab could not store, else the stored one. */
export function readStorageOrMemory(key: string): string | null {
  return unsavedValues.get(key) ?? readStorage(key)
}

/** Store `value` (null removes it); one the browser refuses stays in memory for this tab. */
export function writeStorageOrMemory(key: string, value: string | null): void {
  if (value === null) {
    removeStorage(key)
    unsavedValues.delete(key)
  } else if (writeStorage(key, value)) unsavedValues.delete(key)
  else unsavedValues.set(key, value)
}

/** An unsaved edit of a file and the stored text it began from. */
export interface UnsavedEdit { base: string; text: string }

export type UnsavedEditor = "mobile-source" | "file-canvas"

export function readUnsavedEdit(editor: UnsavedEditor, path: string): UnsavedEdit | null {
  const stored = readStorageOrMemory(`${editor}:${path}`)
  return stored === null ? null : JSON.parse(stored) as UnsavedEdit
}

/** Keep `edit` as the unsaved one of `path`; null forgets it. */
export function storeUnsavedEdit(editor: UnsavedEditor, path: string, edit: UnsavedEdit | null): void {
  writeStorageOrMemory(`${editor}:${path}`, edit && JSON.stringify(edit))
}
