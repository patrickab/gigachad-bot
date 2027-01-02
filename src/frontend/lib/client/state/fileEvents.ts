// Announces to editors and lists which files were moved, changed, removed or closed, on this device or another. Each loaded
// page is a device of its own.
import { subscribeToChanges } from "../streams/changes"

/** A file that changed its path: `from` and `to` are absolute paths. */
export interface FileMove {
  from: string
  to: string
}

type FileMoveListener = (move: FileMove) => void

const localMoveListeners = new Set<FileMoveListener>()
const localChangeListeners = new Set<(path: string) => void>()
const localRemovalListeners = new Set<(path: string) => void>()
const closedListeners = new Set<(path: string) => void>()

/** Tell every `onFileMove` listener that this device moved a file. Call it before any tab follows the new path. */
export function announceFileMove(move: FileMove): void {
  for (const listener of localMoveListeners) listener(move)
}

/** Call `listener` for every file moved on any device. Returns the unsubscribe. */
export function onFileMove(listener: FileMoveListener): () => void {
  localMoveListeners.add(listener)
  const stopRemote = subscribeToChanges((event) => {
    if (event.resource_kind === "document" && event.moved_to) listener({ from: event.resource_key, to: event.moved_to })
  })
  return () => {
    localMoveListeners.delete(listener)
    stopRemote()
  }
}

/** Tell every `onFileChange` listener that the file at `path` changed on disk or by this device, whose own change events never come back. */
export function announceFileChange(path: string): void {
  for (const listener of localChangeListeners) listener(path)
}

/** Call `listener` with every accepted path whose content changed, on any device or on disk. Returns the unsubscribe. */
export function onFileChange(match: string | ((path: string) => boolean), listener: (path: string) => void): () => void {
  const accepts = typeof match === "string" ? (path: string) => path === match : match
  const local = (path: string) => {
    if (accepts(path)) listener(path)
  }
  localChangeListeners.add(local)
  const stopRemote = subscribeToChanges((event) => {
    if (event.resource_kind === "document" && !event.moved_to && accepts(event.resource_key)) listener(event.resource_key)
  })
  return () => {
    localChangeListeners.delete(local)
    stopRemote()
  }
}

/** Tell every `onFileRemoval` listener that this device deleted `path` (a file or a folder). */
export function announceFileRemoval(path: string): void {
  for (const listener of localRemovalListeners) listener(path)
}

/** Call `listener` with every path (a file or a folder) deleted on any device. Returns the unsubscribe. */
export function onFileRemoval(listener: (path: string) => void): () => void {
  localRemovalListeners.add(listener)
  const stopRemote = subscribeToChanges((event) => {
    if (event.resource_kind === "document" && event.operation === "delete") listener(event.resource_key)
  })
  return () => {
    localRemovalListeners.delete(listener)
    stopRemote()
  }
}

/** Tell every `onFileClosed` listener that no tab shows the file at `path` any more. */
export function announceFileClosed(path: string): void {
  for (const listener of closedListeners) listener(path)
}

/** Call `listener` with every file that no tab holds any more; one only hidden in its tab is not closed. Returns the unsubscribe. */
export function onFileClosed(listener: (path: string) => void): () => void {
  closedListeners.add(listener)
  return () => { closedListeners.delete(listener) }
}
