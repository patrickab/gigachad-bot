// Browser storage access that never throws on a server render or with blocked or full storage.
// Also decides where the state of the open window, e.g. its tabs, lies in a browser and in the desktop app.
// Settings are registered in `lib/settings/`, not as keys here.
import { platform } from "@/lib/platform"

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

/** Every browser tab keeps its own state; the desktop app has one window, whose state outlasts a restart. */
const sessionStateStorage = (): Storage => platform.kind === "desktop" ? localStorage : sessionStorage

/** Previews share an origin but not their database, and the bundled desktop app has one origin for every server. */
function sessionStateKey(name: string): string {
  const owners = [process.env.NEXT_PUBLIC_PREVIEW_ID, platform.serverOrigin()].filter(Boolean)
  return [name, ...owners].join("@")
}

/** What this window last stored under `name` with `writeSessionState`, also after a reload and, in the desktop app, a restart. */
export function readSessionState(name: string): string | null {
  try {
    return sessionStateStorage().getItem(sessionStateKey(name))
  } catch {
    return null
  }
}

/** Keep `value` for `readSessionState`; with storage unavailable or full it is not kept. */
export function writeSessionState(name: string, value: string): void {
  try {
    sessionStateStorage().setItem(sessionStateKey(name), value)
  } catch {
    // The state then lasts until the reload
  }
}

const unsavedValues = new Map<string, string>()

/** The value under `key`: the one this tab could not store, else the stored one. */
export function readStorageOrMemory(key: string): string | null {
  return unsavedValues.get(key) ?? readStorage(key)
}

/** The keys under `prefix` that `readStorageOrMemory` has a value for. */
export function storageKeysUnder(prefix: string): string[] {
  const keys = new Set(unsavedValues.keys())
  try {
    for (let index = 0; index < localStorage.length; index++) keys.add(localStorage.key(index)!)
  } catch {
    // Storage is unavailable: what this tab holds is all there is
  }
  return [...keys].filter((key) => key.startsWith(prefix))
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
