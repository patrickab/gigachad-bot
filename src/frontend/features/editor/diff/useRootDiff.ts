// Polls the changed files of a root and fetches each file's patch whenever its stamp changes.
// - A failed patch is asked for again by a later poll: an equal listing then counts as new, which reruns the patch fetch
// - A rerun cancels the fetch before it, so a retry waits until every patch of that fetch is shown
import { useEffect, useRef, useState } from "react"
import { fetchRootDiffFiles, fetchRootFileDiff } from "@/lib/client"
import type { RootDiffFiles } from "@/lib/domain/files"
import { parsePatch, type PatchLine } from "@/lib/diff"
import { usePolling } from "@/hooks/usePolling"
import { useTabShown } from "@/contexts/TabContext"

export type FilePatch = { lines: PatchLine[] | null; failed: boolean; stamp: string }

const POLL_INTERVAL_MS = 2000
const PATCH_WORKERS = 4
/** Every state update compares all file sections, so patches arriving within this time share one. */
const PATCH_BATCH_MS = 50

/**
 * Poll the changed files of `root` and fetch each file's patch whenever its stamp changes.
 *
 * - `changes` is undefined while loading and null when the directory cannot be read
 * - A patch that failed to load is fetched again by the later polls until it loads
 * - `root` must stay constant for one mount: callers key the viewer by root
 * - A `revision` change restarts polling with an immediate run
 * - Polls only while its tab is frontmost or the tab picker previews it (always outside a tab); showing again starts with a run
 */
export function useRootDiff(root: string, revision: number): { changes: RootDiffFiles | null | undefined; patches: Record<string, FilePatch> } {
  const [changes, setChanges] = useState<RootDiffFiles | null | undefined>(undefined)
  const [patches, setPatches] = useState<Record<string, FilePatch>>({})
  const isShown = useTabShown()
  const patchesRef = useRef(patches)
  useEffect(() => { patchesRef.current = patches }, [patches])
  const unshownPatchCountRef = useRef(0)

  const isRetryDue = (listing: RootDiffFiles) =>
    unshownPatchCountRef.current === 0 && listing.files.some((file) => patchesRef.current[file.path]?.failed)

  usePolling(() => fetchRootDiffFiles(root).then(
    (result) => setChanges((previous) => {
      const isUnchanged = previous && JSON.stringify(previous) === JSON.stringify(result)
      return isUnchanged && !isRetryDue(previous) ? previous : result
    }),
    () => setChanges((previous) => previous ?? null),
  ), { intervalMs: POLL_INTERVAL_MS, active: isShown, refreshOnFocus: true, restartKey: revision })

  useEffect(() => {
    if (!changes) return
    let cancelled = false
    const known = patchesRef.current
    const queue = changes.files.filter((file) => {
      const patch = known[file.path]
      return !patch || patch.failed || patch.stamp !== file.stamp
    })
    unshownPatchCountRef.current = queue.length
    let index = 0
    let arrived: Record<string, FilePatch> = {}
    let batchTimer: ReturnType<typeof setTimeout> | undefined
    const showArrived = () => {
      const batch = arrived
      arrived = {}
      batchTimer = undefined
      unshownPatchCountRef.current -= Object.keys(batch).length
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
