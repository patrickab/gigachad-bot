// One Markdown file on disk, edited in its rendered page or as text. Both save by themselves, and changes made elsewhere show at once.
"use client"

import { useCallback, useEffect, useEffectEvent, useLayoutEffect, useRef } from "react"
import { offerReplacedText } from "@/components/ui/ReplacedTexts"
import { TEXT_CODEC, useRootFileDocument, type FileLoadFailure } from "@/hooks/useRootFileDocument"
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
}

/**
 * Edit the Markdown file at `path`.
 *
 * - An edit is merged with what others wrote since. On the same lines their text wins, and a message offers the user's to copy
 * - Typed text is also stored when the document closes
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
  const onRefused = useCallback((edited: string) => offerReplacedText(path, edited, saved() ?? ""), [path, saved])
  const page = usePreviewEdits({ text: value, write, refresh, report, onRefused })

  const pause = useRef<number | undefined>(undefined)
  // Text from elsewhere took the place of the typed one, which must not come back over it
  useLayoutEffect(() => {
    if (value !== typed.current) typed.current = null
  }, [value])

  const storeTyped = async () => {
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
      return false
    }
  }
  // A rename during the pause changes where the text goes
  const latestStore = useRef(storeTyped)
  useLayoutEffect(() => { latestStore.current = storeTyped })
  const storeOnClose = useEffectEvent(() => { void storeTyped() })
  useEffect(() => () => storeOnClose(), [])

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
  }
}
