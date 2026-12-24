// Polls the changed files of a root and fetches each file's patch whenever its stamp changes.
import { useContext, useEffect, useRef, useState } from "react"
import { fetchRootDiffFiles, fetchRootFileDiff } from "@/lib/client"
import type { RootDiffFiles } from "@/lib/domain/files"
import { parsePatch, type PatchLine } from "@/lib/diff"
import { usePolling } from "@/hooks/usePolling"
import { TabPeekContext, useTabValue } from "@/contexts/TabContext"

export type FilePatch = { lines: PatchLine[] | null; failed: boolean; stamp: string }

const POLL_INTERVAL_MS = 2000
const PATCH_WORKERS = 4
/** Every state update compares all file sections, so patches arriving within this time share one. */
const PATCH_BATCH_MS = 50

/**
 * Poll the changed files of `root` and fetch each file's patch whenever its stamp changes.
 *
 * - `changes` is undefined while loading and null when the directory cannot be read
 * - `root` must stay constant for one mount: callers key the viewer by root
 * - A `revision` change restarts polling with an immediate run
 * - Polls only while its tab is frontmost or the tab picker previews it (always outside a tab); showing again starts with a run
 */
export function useRootDiff(root: string, revision: number): { changes: RootDiffFiles | null | undefined; patches: Record<string, FilePatch> } {
  const [changes, setChanges] = useState<RootDiffFiles | null | undefined>(undefined)
  const [patches, setPatches] = useState<Record<string, FilePatch>>({})
  const patchesRef = useRef(patches)
  useEffect(() => { patchesRef.current = patches }, [patches])

  const tab = useTabValue()
  const peeked = useContext(TabPeekContext)
  const shown = !tab || tab.isActive || peeked === tab.tab.id

  usePolling(() => fetchRootDiffFiles(root).then(
    (result) => setChanges((previous) => previous && JSON.stringify(previous) === JSON.stringify(result) ? previous : result),
    () => setChanges((previous) => previous ?? null),
  ), { intervalMs: POLL_INTERVAL_MS, active: shown, refreshOnFocus: true, restartKey: revision })

  useEffect(() => {
    if (!changes) return
    let cancelled = false
    const known = patchesRef.current
    const queue = changes.files.filter((file) => known[file.path]?.stamp !== file.stamp)
    let index = 0
    let arrived: Record<string, FilePatch> = {}
    let batchTimer: ReturnType<typeof setTimeout> | undefined
    const showArrived = () => {
      const batch = arrived
      arrived = {}
      batchTimer = undefined
      setPatches((previous) => ({ ...previous, ...batch }))
    }
    const load = async () => {
      while (!cancelled && index < queue.length) {
        const file = queue[index++]
        let patch: FilePatch
        try {
          const diff = await fetchRootFileDiff(root, file.path)
          patch = { lines: diff.supported && diff.patch ? parsePatch(diff.patch) : null, failed: false, stamp: file.stamp }
        } catch {
          patch = { lines: null, failed: true, stamp: file.stamp }
        }
        if (cancelled) return
        arrived[file.path] = patch
        batchTimer ??= setTimeout(showArrived, PATCH_BATCH_MS)
      }
    }
    for (let worker = 0; worker < Math.min(PATCH_WORKERS, queue.length); worker++) void load()
    // Patches not shown yet are missing in `patchesRef`, so the next run fetches them again
    return () => {
      cancelled = true
      clearTimeout(batchTimer)
    }
  }, [changes, root])

  return { changes, patches }
}
