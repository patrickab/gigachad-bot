// Renaming a tree's row in place.
"use client"

import { useCallback, useState } from "react"

/** A row's inline rename; `submit` rejects with the reason to show. */
export interface InlineRename {
  editing: boolean
  start: () => void
  stop: () => void
  submit: (name: string) => Promise<void>
  /** Select the name without its suffix, e.g. `paper` of `paper.tex`. */
  keepSuffix?: boolean
}

/** Renames one row at a time: `renameOf` gives the row with a unique `key` its `rename`, `start` begins with the row of that key. */
export function useInlineRename() {
  const [renamingKey, setRenamingKey] = useState<string | null>(null)
  const renameOf = useCallback((key: string, submit: (name: string) => Promise<void>, keepSuffix = false): InlineRename => ({
    editing: renamingKey === key,
    start: () => setRenamingKey(key),
    stop: () => setRenamingKey((current) => current === key ? null : current),
    submit,
    keepSuffix,
  }), [renamingKey])
  return { renameOf, start: setRenamingKey }
}
