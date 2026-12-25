// Saving the unsaved text of an open document editor before the document moves to another place, where a new editor reads the stored text.
// - `TextDocumentEditor` registers itself; whoever takes a document out of its tab or window calls `saveOpenDocument` first
import { useEffect, useEffectEvent } from "react"

const editors = new Map<string, Set<() => Promise<boolean>>>()

/** Let `saveOpenDocument(path)` run `save`, which answers false when the text was not stored. The editor tells the user why. */
export function useSavesOnMove(path: string, save: () => Promise<boolean>) {
  const saveNow = useEffectEvent(save)
  useEffect(() => {
    const run = () => saveNow()
    const open = editors.get(path) ?? new Set()
    editors.set(path, open.add(run))
    return () => {
      open.delete(run)
      if (open.size === 0) editors.delete(path)
    }
  }, [path])
}

/** Save what the open editors of `path` hold unsaved. False when one could not: the document then has to stay where it is. */
export async function saveOpenDocument(path: string): Promise<boolean> {
  const saved = await Promise.all([...editors.get(path) ?? []].map((save) => save()))
  return saved.every(Boolean)
}
