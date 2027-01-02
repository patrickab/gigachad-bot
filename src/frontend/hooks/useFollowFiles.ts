// Reports every change of a set of files and folders, whoever made it.
"use client"

import { useEffect, useEffectEvent } from "react"
import { onFileChange, watchFiles } from "@/lib/client"
import { isDiskPath, isInside } from "@/lib/paths"

/**
 * Call `onChange` with the path of every file in `files`, or inside `folders`, that changes: absolute paths on disk or stored keys.
 *
 * - Every watched file and folder is also reported once when its watch starts and once per reconnect, changed or not
 * - Without files and folders it opens no connection, which a share link's visitor must not
 * - A change made by this device can report too, so compare what is read with what is shown
 */
export function useFollowFiles(files: readonly string[], onChange: (path: string) => void, folders: readonly string[] = []): void {
  const changed = useEffectEvent(onChange)
  // Compared by content: the arrays may be fresh each render
  const filesKey = JSON.stringify([...new Set(files)].sort())
  const foldersKey = JSON.stringify([...new Set(folders)].sort())

  useEffect(() => {
    const followedFiles = new Set<string>(JSON.parse(filesKey))
    const followedFolders: string[] = JSON.parse(foldersKey)
    if (followedFiles.size === 0 && followedFolders.length === 0) return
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
