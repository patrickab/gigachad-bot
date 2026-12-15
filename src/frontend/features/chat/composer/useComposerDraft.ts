// The composer's unsent text per conversation, persisted in `localStorage` best effort. Used by `ChatInput`.
// - Typing never depends on the write: a draft `localStorage` refuses (over quota, e.g. filled by other features)
//   stays in memory in this tab, else the controlled textarea would snap back and cap what can be typed or pasted
// - Every composer of the same key reads one value: writes notify this tab, the `storage` event other tabs
// - A draft is stored iff reading it back returns it: `writeStorage` swallows quota errors
"use client"

import { useCallback, useState, useSyncExternalStore, type SetStateAction } from "react"
import { readStorage, removeStorage, writeStorage } from "@/lib/storage"
import { clearChips } from "./composerChips"

const DRAFT_STORAGE_PREFIX = "gigachad:draft:"

/** Drafts `localStorage` refused, by storage key; they win over the older stored text. */
const unsavedDrafts = new Map<string, string>()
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
  return unsavedDrafts.get(storageKey) ?? readStorage(storageKey) ?? ""
}

/** Store `text` under `storageKey` (empty removes it), in memory when `localStorage` refuses it. */
function writeDraft(storageKey: string, text: string): void {
  if (text === "") removeStorage(storageKey)
  else writeStorage(storageKey, text)
  const isStored = (readStorage(storageKey) ?? "") === text
  if (isStored) unsavedDrafts.delete(storageKey)
  else unsavedDrafts.set(storageKey, text)
  for (const listener of listeners) listener()
}

/** The draft key of a chat that has no history file yet, by its tab: what is typed into a new chat survives a reload like any other draft. */
export function newChatDraftKey(tabId: string): string {
  return `tab:${tabId}`
}

/** Drop the stored draft and chips of `draftKey`, e.g. a new chat's once its tab is closed. */
export function forgetComposerDraft(draftKey: string): void {
  writeDraft(`${DRAFT_STORAGE_PREFIX}${draftKey}`, "")
  clearChips(draftKey)
}

/**
 * The composer's unsent text, kept in `localStorage` under `draftKey` so it survives closing the tab or reloading.
 *
 * - `draftKey` names the conversation (a chat's history file, a Pi session), null keeps the text in memory only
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
