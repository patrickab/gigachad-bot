// The composer's unsent text per conversation, persisted in `localStorage` best effort. Used by `ChatInput`.
// - Typing never depends on the write: a draft `localStorage` refuses (over quota, e.g. filled by other features)
//   stays in memory in this tab (`writeStorageOrMemory`), else the controlled textarea would snap back
// - Every composer of the same key reads one value: writes notify this tab, the `storage` event other tabs
"use client"

import { useCallback, useState, useSyncExternalStore, type SetStateAction } from "react"
import { readStorageOrMemory, writeStorageOrMemory } from "@/lib/storage"
import { clearComments, commentsFor, moveComments } from "@/components/content/passages/commentStore"
import { commentsMessage } from "@/components/content/passages/passage"
import { clearChips, moveChips, stagedChips, withChips } from "./composerChips"

const DRAFT_STORAGE_PREFIX = "gigachad:draft:"

const listeners = new Set<() => void>()

function subscribe(listener: () => void): () => void {
  listeners.add(listener)
  window.addEventListener("storage", listener)
  return () => {
    listeners.delete(listener)
    window.removeEventListener("storage", listener)
  }
}

function readDraft(storageKey: string): string {
  return readStorageOrMemory(storageKey) ?? ""
}

/** Store `text` under `storageKey`, an empty one removes it. */
function writeDraft(storageKey: string, text: string): void {
  writeStorageOrMemory(storageKey, text === "" ? null : text)
  for (const listener of listeners) listener()
}

/** The draft key of a chat that has no history file yet, by its tab: what is typed into a new chat survives a reload like any other draft. */
export function newChatDraftKey(tabId: string): string {
  return `tab:${tabId}`
}

/** The draft key of the chat a tab shows: by its history file once it has one. */
export function tabDraftKey(tabId: string, projectSlug: string | null, historyFile: string | null | undefined): string {
  return historyFile ? `chat:${projectSlug ?? ""}:${historyFile}` : newChatDraftKey(tabId)
}

/** Drop the stored draft, chips and comments of `draftKey`, e.g. a new chat's once its tab is closed. */
export function forgetComposerDraft(draftKey: string): void {
  writeDraft(`${DRAFT_STORAGE_PREFIX}${draftKey}`, "")
  clearChips(draftKey)
  clearComments(draftKey)
}

/** Put `text` behind the draft of `draftKey`. */
export function appendComposerDraft(draftKey: string, text: string): void {
  const storageKey = `${DRAFT_STORAGE_PREFIX}${draftKey}`
  writeDraft(storageKey, [readDraft(storageKey), text].filter(Boolean).join("\n\n"))
}

/** Move the unsent text, chips and comments of `from` behind those of `to`, e.g. when a new chat gets its file. */
export function moveComposerDraft(from: string, to: string): void {
  if (from === to) return
  const source = `${DRAFT_STORAGE_PREFIX}${from}`
  appendComposerDraft(to, readDraft(source))
  writeDraft(source, "")
  moveChips(from, to)
  moveComments(from, to)
}

/** The message `draftKey`'s composer would send now, without its attachments. */
export function composerDraftText(draftKey: string): string {
  const text = withChips(readDraft(`${DRAFT_STORAGE_PREFIX}${draftKey}`), stagedChips(draftKey))
  return [text, commentsMessage(commentsFor(draftKey))].filter(Boolean).join("\n\n")
}

/**
 * The composer's unsent text, kept in `localStorage` under `draftKey` so it survives closing the tab or reloading.
 *
 * - `draftKey` names the conversation (a chat's history file, an agent session), null keeps the text in memory only
 * - An empty draft removes its key
 */
export function useComposerDraft(draftKey: string | null): [string, (update: SetStateAction<string>) => void] {
  const storageKey = draftKey === null ? null : `${DRAFT_STORAGE_PREFIX}${draftKey}`
  const stored = useSyncExternalStore(subscribe, () => (storageKey === null ? "" : readDraft(storageKey)), () => "")
  const [inMemory, setInMemory] = useState("")

  const setText = useCallback((update: SetStateAction<string>) => {
    if (storageKey === null) { setInMemory(update); return }
    const next = typeof update === "function" ? update(readDraft(storageKey)) : update
    writeDraft(storageKey, next)
  }, [storageKey])

  return [storageKey === null ? inMemory : stored, setText]
}
