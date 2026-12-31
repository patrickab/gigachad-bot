// Loads a branch's diff from the caller's read and runs the review comments on it.
"use client"

import { useEffect, useMemo, useRef, useState } from "react"
import { useTabShown } from "@/contexts/TabContext"
import { usePageVisible, usePolling } from "@/hooks/usePolling"
import { watchCheckouts } from "@/lib/client"
import type { BranchChanges } from "@/lib/domain/files"
import { errorMessage } from "@/lib/utils"
import { parseBranchDiff, type BranchDiffFile } from "./branchPatch"
import type { StoredReviewNotes } from "./review"
import { useReviewSession, type ReviewTarget } from "./useReviewSession"
import type { FilePatch } from "./useRootDiff"

const NO_FILES: BranchDiffFile[] = []

/** How often a diff is read again that nothing reports on: an unwatched folder, or a failed read. */
const POLL_INTERVAL_MS = 2000

/**
 * The files of the diff `read` answers, undefined until the first answer.
 *
 * - Reads only while `isEnabled`, and again when `revision` changed; the files read last stay until the new ones arrive
 * - `read` must keep its identity: a new one means another diff
 */
export function useBranchDiff(read: () => Promise<BranchChanges>, revision: string | number, isEnabled: boolean): { files: BranchDiffFile[] | undefined; error: string } {
  const [files, setFiles] = useState<BranchDiffFile[]>()
  const [error, setError] = useState("")
  const [currentRead, setCurrentRead] = useState(() => read)
  if (currentRead !== read) {
    setCurrentRead(() => read)
    setFiles(undefined)
    setError("")
  }
  // Stays while disabled, so that neither cancels a pending read nor repeats one once enabled again
  const [readRevision, setReadRevision] = useState<string | number>()
  if (isEnabled && readRevision !== revision) setReadRevision(revision)

  // An answer counts until a newer one shows: dropping it for a newer request would show nothing while files keep changing
  const latestRead = useRef(read)
  const startedReads = useRef(0)
  const shownRead = useRef(0)
  useEffect(() => {
    latestRead.current = read
    if (readRevision === undefined) return
    const ownRead = ++startedReads.current
    const isOvertaken = () => {
      if (latestRead.current !== read || ownRead < shownRead.current) return true
      shownRead.current = ownRead
      return false
    }
    read().then(
      (answer) => {
        if (isOvertaken()) return
        setFiles((shown) => parseBranchDiff(answer, shown))
        setError("")
      },
      (cause: unknown) => {
        if (isOvertaken()) return
        setFiles((shown) => shown ?? NO_FILES)
        setError(errorMessage(cause, "Could not load the changes"))
      },
    )
  }, [read, readRevision])

  return { files, error }
}

/** `read` one at a time: calls during a read share the one that follows it, so what changed meanwhile is in their answer. */
function readOneAtATime<T>(read: () => Promise<T>): () => Promise<T> {
  let running: Promise<T> | null = null
  let following: Promise<T> | null = null
  const start = () => {
    following = null
    running = read().finally(() => { running = null })
    return running
  }
  return () => running === null ? start() : following ??= running.then(start, start)
}

/** The diff `read` answers, live while it shows in the app tab in front: read again whenever a file, a commit or a branch of `checkout` changes. */
export function useLiveBranchDiff(read: () => Promise<BranchChanges>, checkout: string | null, isShown: boolean): { files: BranchDiffFile[] | undefined; error: string } {
  const [revision, setRevision] = useState(0)
  const [isUnwatched, setIsUnwatched] = useState(false)
  const isPageVisible = usePageVisible()
  const isTabShown = useTabShown()
  const isFollowing = isShown && isTabShown && isPageVisible
  // A read takes a snapshot of the whole checkout, which can last longer than the time between two changes or polls
  const queuedRead = useMemo(() => readOneAtATime(read), [read])
  const diff = useBranchDiff(queuedRead, revision, isFollowing)

  useEffect(() => {
    if (!isFollowing || checkout === null) return
    const readAgain = () => setRevision((value) => value + 1)
    const onChange = () => {
      setIsUnwatched(false)
      readAgain()
    }
    const stopWatching = watchCheckouts([checkout], onChange, { onSaved: readAgain, onUnwatched: () => setIsUnwatched(true) })
    return () => {
      stopWatching()
      // Nobody tells what changes meanwhile, so the diff is read once it shows again
      readAgain()
    }
  }, [isFollowing, checkout])

  const isPollNeeded = isUnwatched || diff.error !== ""
  usePolling(() => setRevision((value) => value + 1), { intervalMs: isPollNeeded ? POLL_INTERVAL_MS : null, active: isFollowing })
  return diff
}

/** The review of `files` as the diff views take it: the comments `storedNotes` holds, sent to `target`. */
export function useBranchReview(storedNotes: StoredReviewNotes, files: BranchDiffFile[] | undefined, target: ReviewTarget) {
  const shownFiles = files ?? NO_FILES
  const patches = useMemo<Record<string, FilePatch>>(() => Object.fromEntries(shownFiles.map((file) => [file.path, file.patch])), [shownFiles])
  const session = useReviewSession(storedNotes, target, shownFiles, patches)
  return { ...session, patches, canSend: target.canSend }
}
