// One Markdown file on disk, edited in its rendered page or as text. Both save by themselves, and changes made elsewhere show at once.
"use client"

import { useCallback, useEffect, useEffectEvent, useLayoutEffect, useRef } from "react"
import { TEXT_CODEC, isRefusedOverStored, useRootFileDocument, type FileLoadFailure } from "@/hooks/useRootFileDocument"
import { writeRootFile } from "@/lib/client"
import { errorMessage } from "@/lib/utils"
import { usePreviewEdits } from "./usePreviewEdits"

const TYPING_SAVE_MS = 400

export interface MarkdownDocument {
  /** Null while it loads and after a failed load. */
  text: string | null
  loadError: FileLoadFailure | null
  /** Take a finished edit of the rendered page. */
  editPage: (next: string) => void
  /** Take the text as typed so far, stored in the next typing pause. */
  typeSource: (next: string) => void
  /** Store what is not stored yet. False when it could not be or was refused, `report` then got the reason. */
  settle: () => Promise<boolean>
  /** Like `settle`, for the user asking to save: refused text replaces the other text. */
  save: () => Promise<boolean>
}

/**
 * Edit the Markdown file at `path`.
 *
 * - An edit is merged with what others wrote since. On the same lines it is refused
 * - A refused page edit disappears. Refused typed text stays and is stored only by `save`, which replaces the other text
 * - Typed text is also stored when the document closes, except refused text
 * - Another `path` is the same file renamed
 */
export function useMarkdownDocument(path: string, report: (notice: string | null) => void): MarkdownDocument {
  const write = useCallback((next: string, base: string) => writeRootFile(path, next, base), [path])
  const { value, loadError, refresh, setValue, persist, saved } = useRootFileDocument({ path, codec: TEXT_CODEC, write, blankWhenMissing: false, followsRename: true })
  const page = usePreviewEdits({ text: value, write, refresh, report })

  const typed = useRef<string | null>(null)
  const pause = useRef<number | undefined>(undefined)
  const isRefused = useRef(false)
  // Text from elsewhere took the place of the typed one, which must not come back over it
  useLayoutEffect(() => {
    if (value === typed.current) return
    typed.current = null
    isRefused.current = false
  }, [value])

  const storeTyped = async (replacesRefusing = false) => {
    window.clearTimeout(pause.current)
    const next = typed.current
    if (next === null) return true
    const wouldReplaceOthers = isRefused.current && next !== saved()
    if (wouldReplaceOthers && !replacesRefusing) return false
    try {
      const isTakenBack = next === saved()
      await persist(next, true)
      // Changes made elsewhere were passed over while the text was unsaved, and no write brings them in
      if (isTakenBack) void refresh()
      isRefused.current = false
      if (typed.current === next) typed.current = null
      report(null)
      return true
    } catch (cause) {
      isRefused.current = isRefusedOverStored(cause)
      report(isRefused.current
        ? "The file changed on disk in the same lines. Ctrl+S replaces that with your text, closing drops yours."
        : errorMessage(cause, "The text was not saved"))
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
    save: async () => await page.settled() && await storeTyped(true),
  }
}
