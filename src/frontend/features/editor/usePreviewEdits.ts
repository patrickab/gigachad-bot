// Edits made in a rendered Markdown preview, also beside Neovim, written straight to the file.
"use client"

import { useCallback, useLayoutEffect, useRef, useState } from "react"
import { isFileGone, isRefusedOverStored } from "@/hooks/useRootFileDocument"
import { errorMessage } from "@/lib/utils"

interface PreviewEditsOptions {
  /** The file's text as last read. */
  text: string | null
  /** Neovim's text while it has unsaved edits. */
  unsaved?: string | null
  /** Hand the edit from `base` to `next` to Neovim, false when it takes none. */
  editUnsaved?: (next: string, base: string) => boolean
  /** Store `next`, made from `base`, answering the stored text when it was merged. Rejects with an `ApiError` of status 409 when the file changed in the same lines or is gone. */
  write: (next: string, base: string) => Promise<string | void>
  /** Bring `text` to what the file holds now, where possible. Never rejects. */
  refresh: () => Promise<void>
  /** Why the latest edit was not saved, null once one was. */
  report: (notice: string | null) => void
  /** Gets an edit refused for good and why. True when it tells the user, `report` then stays silent and the edit counts as settled. */
  onRefused?: (edited: string, cause: unknown) => boolean
}

const hasNoNeovim = () => false

const isRefused = (cause: unknown) => isRefusedOverStored(cause) || isFileGone(cause)

function failureNotice(cause: unknown): string {
  return isRefusedOverStored(cause)
    ? "The file changed on disk in the same lines, so the edit was not saved. Make it again if you still want it."
    : errorMessage(cause, "The edit was not saved")
}

/** The preview's own latest text, made while the file's text was `over`. Once stored it gives way to the next text the file takes. */
interface OwnText { text: string; over: string; isStored: boolean }

/**
 * The text a preview shows and its `edit` handler, which changes with the callbacks passed in.
 *
 * - An edit is stored at once, merged with changes made elsewhere meanwhile. Made in or beside Neovim's unsaved edits it goes to Neovim too, and those stay unsaved. So does an edit of a file that is gone
 * - The preview shows the latest edit until the file has it. An edit that could not be saved is reported and disappears
 * - `settled` waits for the edits made so far, false when the last one was not saved
 */
export function usePreviewEdits({ text: storedText, unsaved = null, editUnsaved = hasNoNeovim, write, refresh, report, onRefused }: PreviewEditsOptions) {
  const text = unsaved ?? storedText
  const [own, setOwn] = useState<OwnText | null>(null)
  const hasFileMovedOn = own !== null && own.isStored && text !== own.over
  // Dropped for good: the file can come back to the text it held before the edit
  if (hasFileMovedOn) setOwn(null)
  const shownText = own === null || hasFileMovedOn ? text : own.text
  // The text the next edit is made from: a second edit can come before the first one is rendered
  const source = useRef(shownText)
  useLayoutEffect(() => { source.current = shownText }, [shownText])
  const fileText = useRef(text)
  useLayoutEffect(() => { fileText.current = text }, [text])
  const hasUnsaved = useRef(unsaved !== null)
  useLayoutEffect(() => { hasUnsaved.current = unsaved !== null }, [unsaved])
  const lastWrite = useRef<Promise<boolean>>(Promise.resolve(true))
  const failed = useRef<{ text: string; base: string } | null>(null)

  const edit = useCallback((next: string) => {
    const madeFrom = source.current
    const over = fileText.current
    if (madeFrom === null || over === null) return
    source.current = next
    setOwn({ text: next, over, isStored: false })
    const isMadeFromUnsaved = hasUnsaved.current
    const isLatest = () => lastWrite.current === run
    // One write at a time: overlapping ones could leave the older text on disk
    const run: Promise<boolean> = lastWrite.current.then(async () => {
      // An edit on top of a failed one carries both
      const base = failed.current?.text === madeFrom ? failed.current.base : madeFrom
      let settled: OwnText | null = null
      let failure: unknown = null
      try {
        let refusal: unknown = null
        const stored = await write(next, base).catch((cause: unknown) => {
          if (!isRefused(cause)) throw cause
          refusal = cause
        })
        // The file refuses an edit of unsaved lines and sees one that removes them as no change, so Neovim gets it as well.
        // The edit of a file that is gone has no other place
        const concernsNeovim = isMadeFromUnsaved || hasUnsaved.current || isFileGone(refusal)
        const isInNeovim = concernsNeovim && editUnsaved(next, base)
        if (refusal !== null && !isInNeovim) throw refusal
        // The stored text lacks Neovim's unsaved edits, which `next` was made from
        settled = { text: concernsNeovim ? next : stored ?? next, over, isStored: true }
        failed.current = null
        report(isFileGone(refusal) ? failureNotice(refusal) : null)
      } catch (cause) {
        failed.current = { text: next, base }
        failure = cause
      }
      if (isLatest()) await refresh()
      const isTold = isLatest() && isRefused(failure) && onRefused?.(next, failure) === true
      if (isTold) report(null)
      else if (failure !== null) report(failureNotice(failure))
      if (!isLatest()) return settled !== null
      failed.current = null
      setOwn(settled)
      // A failed edit is gone from the preview: it holds up nothing later
      if (settled === null) lastWrite.current = Promise.resolve(true)
      return settled !== null || isTold
    })
    lastWrite.current = run
  }, [write, editUnsaved, refresh, report, onRefused])

  const settled = useCallback(() => lastWrite.current, [])

  return { shownText, edit, settled }
}
