// Calls back with every changed file of a watch set: disk files through the file watch, stored keys through the
// change feed (other devices) and this device's own announcements.
"use client"

import { useEffect, useEffectEvent } from "react"
import { onFileChange, watchFiles } from "@/lib/client"
import { isDiskPath, isInside } from "@/lib/paths"

/**
 * Call `onChange` with the path of every file in `files`, or inside `folders`, that changes, whoever wrote it.
 *
 * - Absolute paths are watched on disk, stored keys are not watched and hear the sync feed's change events and `announceFileChange`
 * - A folder reports the changed file inside it, and its own path once it is watched and once per reconnect
 * - A change made by this device can report too, so compare what is read with what is shown
 * - The latest `onChange` is always called and the arrays may be fresh each render, only their content decides what is watched
 */
export function useFollowFiles(files: readonly string[], onChange: (path: string) => void, folders: readonly string[] = []): void {
  const changed = useEffectEvent(onChange)
  const filesKey = JSON.stringify([...new Set(files)].sort())
  const foldersKey = JSON.stringify([...new Set(folders)].sort())

  useEffect(() => {
    const followedFiles = new Set<string>(JSON.parse(filesKey))
    const followedFolders: string[] = JSON.parse(foldersKey)
    const stopWatching = watchFiles({ files: [...followedFiles].filter(isDiskPath), folders: followedFolders.filter(isDiskPath) })
    const stopListening = onFileChange(
      (path) => followedFiles.has(path) || followedFolders.some((folder) => isInside(path, folder)),
      (path) => changed(path),
    )
    return () => {
      stopListening()
      stopWatching()
    }
  }, [filesKey, foldersKey])
}
