// The sidebar's inline rename of project and mounted files, used by its file rows (`workspaceTree.ts`).
// - `renameDocument` of `@/lib/client` announces the moved files and re-reads the lists, nothing to refresh here
// - The path a row holds can be stale once opening it moved the file, so the caller supplies the current one
"use client"

import { renameDocument } from "@/lib/client"

/** The file a rename is about: `scope` is its project's slug, empty for a mounted file shown outside any project. */
export interface RenameTarget {
  path: string
  name: string
  scope: string
}

/**
 * Rename of sidebar files: project files (stored or on disk) and mounted files. Rejects with the reason, e.g. a taken name.
 *
 * `currentPath` answers the path a target has now, when opening it moved the file since the row showed it.
 */
export function useFileRename(currentPath: (target: RenameTarget) => string) {
  const renameFile = async (target: RenameTarget, name: string) => {
    await renameDocument(target.scope, currentPath(target), name)
  }
  return { renameFile }
}
