// How much of a diff is drawn: first what a pane shows, then by itself the rest, or all at once on request.
import { useCallback, useEffect, useState, type RefObject } from "react"
import { flushSync } from "react-dom"
import { centerGrowth, isSidebarBeside } from "@/components/ui/center"
import type { RootDiffFiles } from "@/lib/domain/files"
import type { FilePatch } from "./useRootDiff"

/** More than the tallest pane shows. */
const FIRST_ROWS = 150
/** What a file's header, padding and gap take, in rows. */
const FILE_FRAME_ROWS = 3
/** A sidebar the diff opens starts to move the pane's edge only some frames later. */
const SETTLED_FRAMES = 3

/** For each file with rows among the first ones, how many of its rows are drawn: Infinity for all. */
function firstRowLimits(files: RootDiffFiles["files"], patches: Record<string, FilePatch>): number[] {
  const limits: number[] = []
  let rowsLeft = FIRST_ROWS
  for (const file of files) {
    if (rowsLeft <= 0) break
    // Side by side it can be fewer rows, never more
    const rowCount = patches[file.path]?.lines?.length ?? 0
    limits.push(rowCount <= rowsLeft ? Infinity : rowsLeft)
    rowsLeft -= rowCount + FILE_FRAME_ROWS
  }
  return limits
}

/** The left sidebar stands open and has arrived: it no longer moves the pane's edge. */
const isSidebarAtRest = () => isSidebarBeside.get() && centerGrowth.get()() === 0

/** Calls `onSettled` after a paint, once `element` kept its width: one frame beside a sidebar at rest, else some. Returns what stops it. */
function whenWidthSettled(element: HTMLElement, onSettled: () => void): () => void {
  let timer: ReturnType<typeof setTimeout> | undefined
  let width = element.getBoundingClientRect().width
  let settledFrames = 0
  const check = () => {
    const newWidth = element.getBoundingClientRect().width
    settledFrames = newWidth === width ? settledFrames + 1 : 0
    width = newWidth
    if (settledFrames < (isSidebarAtRest() ? 1 : SETTLED_FRAMES)) frame = requestAnimationFrame(check)
    else timer = setTimeout(onSettled)
  }
  let frame = requestAnimationFrame(check)
  return () => {
    cancelAnimationFrame(frame)
    clearTimeout(timer)
  }
}

/**
 * How many rows of a file are drawn: Infinity for all, 0 for a file that is not there yet.
 *
 * - Files and rows are only appended, without a stand-in for those to come: a guessed height would move what is on screen
 * - The rest waits for the patches of the first files, then until `container` keeps its width: while a sidebar opens beside it, each width would lay out all lines anew
 * - Once all is drawn, later changes of the files are drawn at once; without `files` it starts over
 */
export function useDrawnRows(container: RefObject<HTMLElement | null>, files: RootDiffFiles["files"] | undefined, patches: Record<string, FilePatch>) {
  const [isAllAsked, setAllAsked] = useState(false)
  if (!files && isAllAsked) setAllAsked(false)

  const firstLimits = isAllAsked ? null : firstRowLimits(files ?? [], patches)
  const isComplete = firstLimits === null || (firstLimits.length === files?.length && firstLimits.every((limit) => limit === Infinity))
  const rowLimitOf = (index: number) => firstLimits === null ? Infinity : firstLimits[index] ?? 0

  const areFirstRowsRead = files?.slice(0, firstLimits?.length).every((file) => patches[file.path]) ?? false
  const isRestWaiting = areFirstRowsRead && !isAllAsked
  useEffect(() => {
    if (isRestWaiting && container.current) return whenWidthSettled(container.current, () => setAllAsked(true))
  }, [isRestWaiting, container])

  /** Everything is in the page when it returns; for event handlers that go to a place not drawn yet. */
  const drawAll = useCallback(() => flushSync(() => setAllAsked(true)), [])
  return { rowLimitOf, isComplete, drawAll }
}
