// Edits made in a rendered Markdown preview, written straight to the file: for the workbench and for the document editor beside Neovim.
// - Each edit names the text it was made from, so the backend merges it with changes made elsewhere meanwhile or refuses it
// - While Neovim has unsaved edits the preview shows them. An edit then stores only itself and also goes to Neovim: the file refuses one made in unsaved lines, and takes one that removes them as no change
// - The preview shows its own latest edit until every write is answered: an echo of an earlier write would take it away again
"use client"

import { useCallback, useLayoutEffect, useRef, useState } from "react"
import { ApiError } from "@/lib/client"
import { errorMessage } from "@/lib/utils"

interface PreviewEditsOptions {
  /** The file's text as last read, null while unknown. */
  text: string | null
  /** Neovim's text while it has unsaved edits, null otherwise. */
  unsaved: string | null
  /** Hand the edit from `base` to `next` to Neovim, false when it takes none. */
  editUnsaved: (next: string, base: string) => boolean
  /** Store `next`, made from `base`, answering the stored text when it was merged. Rejects with an `ApiError` of status 409 when the file changed in the same lines. */
  write: (next: string, base: string) => Promise<string | void>
  /** Bring `text` to what the file holds now, which can fail while Neovim's session is not open. Never rejects. */
  refresh: () => Promise<void>
  /** Why the latest edit was not saved, null once one was. */
  report: (notice: string | null) => void
}

const isRefused = (cause: unknown) => cause instanceof ApiError && cause.status === 409

function failureNotice(cause: unknown): string {
  return isRefused(cause)
    ? "The file changed on disk in the same lines, so the edit was not saved. Make it again if you still want it."
    : errorMessage(cause, "The edit was not saved")
}

/** The preview's own latest text, made while the file's text was `over`. Once stored it gives way to the next text the file takes. */
interface OwnText { text: string; over: string; isStored: boolean }

/**
 * The text a preview shows and its `edit` handler. Pass stable callbacks: `edit` changes with them, and the preview renders again.
 *
 * - Writes run one at a time, overlapping ones could leave the older text on disk
 * - An edit made on top of one that failed carries both, so it is written over the text the failed one was made from
 * - After the last write the preview shows the file's text again. While `text` did not follow, it keeps showing what was stored
 * - When the last write failed, the preview goes back to the file's text at once
 * - `settled` waits for the edits made so far, false when the last one was not saved
 */
export function usePreviewEdits({ text: storedText, unsaved, editUnsaved, write, refresh, report }: PreviewEditsOptions) {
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
    const run: Promise<boolean> = lastWrite.current.then(async () => {
      const base = failed.current?.text === madeFrom ? failed.current.base : madeFrom
      let settled: OwnText | null = null
      try {
        let refusal: unknown = null
        const stored = await write(next, base).catch((cause: unknown) => {
          if (!isRefused(cause)) throw cause
          refusal = cause
        })
        const concernsNeovim = isMadeFromUnsaved || hasUnsaved.current
        const isInNeovim = concernsNeovim && editUnsaved(next, base)
        if (refusal !== null && !isInNeovim) throw refusal
        // The stored text lacks Neovim's unsaved edits, which `next` was made from
        settled = { text: concernsNeovim ? next : stored ?? next, over, isStored: true }
        failed.current = null
        report(null)
      } catch (cause) {
        failed.current = { text: next, base }
        report(failureNotice(cause))
      }
      if (isLatest()) await refresh()
      if (!isLatest()) return settled !== null
      failed.current = null
      setOwn(settled)
      // A failed edit is gone from the preview: it holds up nothing later
      if (settled === null) lastWrite.current = Promise.resolve(true)
      return settled !== null
    })
    lastWrite.current = run
  }, [write, editUnsaved, refresh, report])

  const settled = useCallback(() => lastWrite.current, [])

  return { shownText, edit, settled }
}
