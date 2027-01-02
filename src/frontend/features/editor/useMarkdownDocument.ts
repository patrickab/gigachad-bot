// One Markdown file on disk, edited in its rendered page or as text. Both save by themselves, and changes made elsewhere show at once.
"use client"

import { useCallback, useEffect, useEffectEvent, useLayoutEffect, useRef } from "react"
import { linesReplacedBy, offerLostText, offerReplacedText } from "@/components/ui/ReplacedTexts"
import { isFileGone, TEXT_CODEC, useRootFileDocument, type FileLoadFailure } from "@/hooks/useRootFileDocument"
import { writeRootFile } from "@/lib/client"
import { errorMessage } from "@/lib/utils"
import { usePreviewEdits } from "./usePreviewEdits"

const TYPING_SAVE_MS = 400
const REMOVAL_REFUSED = "The lines you removed changed on disk, so they are back."

export interface MarkdownDocument {
  /** Null while it loads and after a failed load. */
  text: string | null
  loadError: FileLoadFailure | null
  /** Take a finished edit of the rendered page. */
  editPage: (next: string) => void
  /** Take the text as typed so far, stored in the next typing pause. */
  typeSource: (next: string) => void
  /** Store what is not stored yet. False when it could not be, `report` then got the reason. */
  settle: () => Promise<boolean>
  /** `settle` before the editor is left: typed text of a file that is gone is offered to copy and does not hold it back. */
  settleToLeave: () => Promise<boolean>
}

/**
 * Edit the Markdown file at `path`.
 *
 * - An edit is merged with what others wrote since. On the same lines their text wins, and a message offers the user's to copy
 * - Typed text is also stored when the document closes. When that fails, a message offers it to copy
 * - A file that is gone is not written anew. Typed text stays in the editor until it is left, then it is offered to copy like a page edit
 * - Another `path` is the same file renamed
 */
export function useMarkdownDocument(path: string, report: (notice: string | null) => void): MarkdownDocument {
  const write = useCallback((next: string, base: string) => writeRootFile(path, next, base), [path])
  const typed = useRef<string | null>(null)
  const onReplaced = useCallback((dropped: string, stored: string) => {
    typed.current = null
    if (!offerReplacedText(path, dropped, stored)) report(REMOVAL_REFUSED)
  }, [path, report])
  const { value, loadError, refresh, setValue, persist, saved } = useRootFileDocument({ path, codec: TEXT_CODEC, write, blankWhenMissing: false, followsRename: true, onReplaced })
  const offerUnsaved = useCallback((edited: string) => offerLostText(path, linesReplacedBy(saved() ?? "", edited), "unsaved"), [path, saved])
  const onRefused = useCallback((edited: string, cause: unknown) => {
    if (!isFileGone(cause)) return offerReplacedText(path, edited, saved() ?? "")
    offerUnsaved(edited)
    return false
  }, [path, saved, offerUnsaved])
  const page = usePreviewEdits({ text: value, write, refresh, report, onRefused })

  const pause = useRef<number | undefined>(undefined)
  // Text from elsewhere took the place of the typed one, which must not come back over it
  useLayoutEffect(() => {
    if (value !== typed.current) typed.current = null
  }, [value])

  const offerTyped = () => {
    if (typed.current === null) return
    offerUnsaved(typed.current)
    // So that no later save offers it again
    typed.current = null
  }
  const storeTyped = async (isLeaving = false) => {
    window.clearTimeout(pause.current)
    const next = typed.current
    if (next === null) return true
    try {
      const isTakenBack = next === saved()
      report(null)
      await persist(next, true)
      // Changes made elsewhere were passed over while the text was unsaved, and no write brings them in
      if (isTakenBack) void refresh()
      if (typed.current === next) typed.current = null
      return true
    } catch (cause) {
      report(errorMessage(cause, "The text was not saved"))
      // No save can store it, so holding the editor open would only trap it
      if (!isLeaving || !isFileGone(cause)) return false
      offerTyped()
      return true
    }
  }
  // A rename during the pause changes where the text goes
  const latestStore = useRef(storeTyped)
  useLayoutEffect(() => { latestStore.current = storeTyped })
  const storeOnClose = useEffectEvent(async () => {
    if (!await storeTyped()) offerTyped()
  })
  useEffect(() => () => { void storeOnClose() }, [])

  return {
    text: page.shownText,
    loadError,
    editPage: page.edit,
    typeSource: (next) => {
      typed.current = next
      setValue(next)
      window.clearTimeout(pause.current)
      pause.current = window.setTimeout(() => void latestStore.current(), TYPING_SAVE_MS)
    },
    settle: async () => await page.settled() && await storeTyped(),
    settleToLeave: async () => await page.settled() && await storeTyped(true),
  }
}
