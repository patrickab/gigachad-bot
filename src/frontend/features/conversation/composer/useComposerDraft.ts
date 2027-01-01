// What a conversation's composer holds unsent, by draft key: its text, and what moves or goes together with it (chips, attachments, comments).
"use client"

import { useCallback, useLayoutEffect, useSyncExternalStore, type SetStateAction } from "react"
import type { Attachment } from "@/lib/domain/types"
import { clearComments, commentsFor, moveComments } from "@/components/content/passages/commentStore"
import { commentsMessage } from "@/components/content/passages/passage"
import { clearChips, moveChips, stagedChips, withChips } from "./composerChips"
import { createDraftStore, useDraftValue } from "./draftStore"
import { clearDraftAttachments, moveDraftAttachments } from "./useDraftAttachments"

const textStore = createDraftStore<string>({
  storagePrefix: "gigachad:draft:",
  empty: "",
  isEmpty: (text) => text === "",
  parse: (stored) => stored,
  serialize: (text) => text,
})

const isBlank = (text: string) => text.trim() === ""

/** The draft key of a chat that has no history file yet, by its tab. */
export function newChatDraftKey(tabId: string): string {
  return `tab:${tabId}`
}

/** The draft key of the chat a tab shows: by its history file once it has one. */
export function tabDraftKey(tabId: string, projectSlug: string | null, historyFile: string | null | undefined): string {
  return historyFile ? `chat:${projectSlug ?? ""}:${historyFile}` : newChatDraftKey(tabId)
}

/** Drop the text, chips, attachments and comments of `draftKey`. */
export function forgetComposerDraft(draftKey: string): void {
  textStore.write(draftKey, "")
  clearChips(draftKey)
  clearDraftAttachments(draftKey)
  clearComments(draftKey)
}

export function appendComposerDraft(draftKey: string, text: string): void {
  updateComposerDraft(draftKey, (draft) => [draft, text].filter(Boolean).join("\n\n"))
}

/** Change the text of `draftKey` without following it, as `useComposerDraft` does. */
export function updateComposerDraft(draftKey: string, update: (draft: string) => string): void {
  textStore.write(draftKey, update(textStore.read(draftKey)))
}

/** Move the text, chips, attachments and comments of `from` behind those of `to`. Attachments `fitting` leaves out are dropped: not every composer can send what another took. */
export function moveComposerDraft(from: string, to: string, fitting?: (attachments: Attachment[]) => Attachment[]): void {
  if (from === to) return
  appendComposerDraft(to, textStore.read(from))
  textStore.write(from, "")
  moveChips(from, to)
  moveDraftAttachments(from, to, fitting)
  moveComments(from, to)
}

/** The message the composer of `draftKey` would send now, without its attachments. */
export function composerDraftText(draftKey: string): string {
  const text = withChips(textStore.read(draftKey), stagedChips(draftKey))
  return [text, commentsMessage(commentsFor(draftKey))].filter(Boolean).join("\n\n")
}

/** Whether the composer of `draftKey` holds text; unlike `useComposerDraft` it does not render on every keystroke. */
export function useHasDraftText(draftKey: string): boolean {
  return useSyncExternalStore(textStore.subscribe, () => !isBlank(textStore.read(draftKey)), () => false)
}

export interface ComposerDraft {
  /** For display: behind `readText` by what was typed since the last frame. */
  text: string
  /** With everything typed so far. */
  readText: () => string
  setText: (update: SetStateAction<string>) => void
  /** `setText` for each typed change: `text` follows once per frame, at once when the draft turns blank or stops being so. */
  typeText: (typed: string) => void
}

/**
 * The unsent text of the composer of `draftKey`; null keeps it in memory until the composer unmounts.
 *
 * `showText` (a stable function) hands every change to the editor: `text` stays the same, and so says nothing, when a
 * change takes back what was typed since the last frame.
 */
export function useComposerDraft(draftKey: string | null, showText: (text: string) => void): ComposerDraft {
  const { key, value: text } = useDraftValue(textStore, draftKey)
  useLayoutEffect(() => {
    const showDraft = () => showText(textStore.read(key))
    // A draft moved to this key in the same render leaves `text` as it was, while the editor was emptied with the old key
    showDraft()
    return textStore.subscribe(showDraft)
  }, [key, showText])
  const readText = useCallback(() => textStore.read(key), [key])
  const setText = useCallback((update: SetStateAction<string>) => {
    updateComposerDraft(key, typeof update === "function" ? update : () => update)
  }, [key])
  const typeText = useCallback((typed: string) => {
    const changesSendability = isBlank(typed) !== isBlank(textStore.read(key))
    if (changesSendability) textStore.write(key, typed)
    else textStore.writeTyped(key, typed)
  }, [key])
  return { text, readText, setText, typeText }
}
