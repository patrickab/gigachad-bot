// Reads the changed files of a root whenever the checkout watch reports a change, and each file's patch whenever its stamp changes.
// - Idle it asks nothing. It polls only while something would otherwise stay wrong: a failed list or patch, or a checkout
//   the server does not watch
// - A failed patch is asked for again by the poll: an equal listing then counts as new, which reruns the patch fetch
// - A rerun cancels the fetch before it, so a retry waits until every patch of that fetch is shown
import { useCallback, useEffect, useRef, useState } from "react"
import { fetchRootDiffFiles, fetchRootFileDiff, watchCheckouts } from "@/lib/client"
import type { RootDiffFiles } from "@/lib/domain/files"
import { parsePatch, type PatchLine } from "@/lib/diff"
import { createBuildQueue as createReadQueue } from "@/lib/latexBuildQueue"
import { usePageVisible, usePolling } from "@/hooks/usePolling"
import { useTabShown } from "@/contexts/TabContext"

export type FilePatch = { lines: PatchLine[] | null; failed: boolean; stamp: string }

const POLL_INTERVAL_MS = 2000
const PATCH_WORKERS = 4
/** Every state update compares all file sections, so patches arriving within this time share one. */
const PATCH_BATCH_MS = 50

const hasFailedPatch = (listing: RootDiffFiles, patches: Record<string, FilePatch>) =>
  listing.files.some((file) => patches[file.path]?.failed)

/**
 * Follow the changed files of `root` and fetch each file's patch whenever its stamp changes.
 *
 * - `changes` is undefined while loading and null when the directory cannot be read
 * - A list or patch that failed to load is asked for again every 2 s until it loads
 * - `root` must stay constant for one mount: callers key the viewer by root
 * - Reads when it becomes visible, on a `revision` change, on window focus, and on every report of the checkout watch
 * - Reads only while the page is visible and its tab is frontmost or previewed by the tab picker (always outside a tab)
 * - List reads never overlap: what asks during one gets one more read after it
 */
export function useRootDiff(root: string, revision: number): { changes: RootDiffFiles | null | undefined; patches: Record<string, FilePatch> } {
  const [changes, setChanges] = useState<RootDiffFiles | null | undefined>(undefined)
  const [patches, setPatches] = useState<Record<string, FilePatch>>({})
  const [hasListFailed, setHasListFailed] = useState(false)
  const [isUnwatched, setIsUnwatched] = useState(false)
  const isTabShown = useTabShown()
  const isPageVisible = usePageVisible()
  const isShown = isTabShown && isPageVisible
  const isShownRef = useRef(false)
  const patchesRef = useRef(patches)
  useEffect(() => { patchesRef.current = patches }, [patches])
  const unshownPatchCountRef = useRef(0)

  const readList = useCallback(async () => {
    // A read asked for during another one may come due after the view was hidden
    if (!isShownRef.current) return
    const isRetryDue = (listing: RootDiffFiles) =>
      unshownPatchCountRef.current === 0 && hasFailedPatch(listing, patchesRef.current)
    try {
      const result = await fetchRootDiffFiles(root)
      setHasListFailed(false)
      setChanges((previous) => {
        const isUnchanged = previous && JSON.stringify(previous) === JSON.stringify(result)
        return isUnchanged && !isRetryDue(previous) ? previous : result
      })
    } catch {
      setHasListFailed(true)
      setChanges((previous) => previous ?? null)
    }
  }, [root])
  // One queue for the whole mount, so a read begun before the view was hidden or `revision` changed is not overlapped either
  const readQueueRef = useRef<(() => Promise<void>) | null>(null)
  const requestList = useCallback(() => (readQueueRef.current ??= createReadQueue(readList))(), [readList])

  useEffect(() => {
    if (!isShown) return
    isShownRef.current = true
    const request = () => { void requestList() }
    request()
    window.addEventListener("focus", request)
    const onChange = () => {
      // Also told after a reconnect, when the server says anew whether it watches
      setIsUnwatched(false)
      request()
    }
    const stopWatching = watchCheckouts([root], onChange, { onSaved: request, onUnwatched: () => setIsUnwatched(true) })
    return () => {
      isShownRef.current = false
      window.removeEventListener("focus", request)
      stopWatching()
    }
  }, [isShown, root, revision, requestList])

  // An unwatched checkout has no source of change, and no report follows a failed read
  const isPollNeeded = isUnwatched || hasListFailed || (!!changes && hasFailedPatch(changes, patches))
  usePolling(requestList, { intervalMs: isPollNeeded ? POLL_INTERVAL_MS : null, active: isShown })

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
