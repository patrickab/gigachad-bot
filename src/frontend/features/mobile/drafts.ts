// The phone composers' drafts, one per conversation: what is typed, the files attached and the message on its way.
// - Lives outside the screens: switching the kind of a new session or leaving a screen keeps text and files, a send that
//   ends after its screen was left still settles its draft, and one draft is never sent twice at once
// - The text, that of a message on its way included, is kept on the device: phones drop pages in the background. Files are
//   kept until the page is dropped
"use client"

import { useCallback, useSyncExternalStore } from "react"
import { cancelInteraction } from "@/lib/perf"
import { readStorageOrMemory, writeStorageOrMemory } from "@/lib/storage"
import { describeError } from "@/lib/utils"

export interface DraftMessage {
  text: string
  files: readonly File[]
}

export interface Draft extends DraftMessage {
  /** The message being sent; what is typed meanwhile is the next one. */
  outgoing: DraftMessage | null
  /** Why the last message was not sent. */
  error: string | null
}

const STORAGE_PREFIX = "mobile-draft:"
const NOTHING: DraftMessage = { text: "", files: [] }

const drafts = new Map<string, Draft>()
const listeners = new Map<string, Set<() => void>>()

const joined = (...texts: string[]): string => texts.filter(Boolean).join("\n\n")

export function readDraft(key: string): Draft {
  const held = drafts.get(key)
  if (held) return held
  const draft: Draft = { ...NOTHING, text: readStorageOrMemory(STORAGE_PREFIX + key) ?? "", outgoing: null, error: null }
  drafts.set(key, draft)
  return draft
}

export function updateDraft(key: string, change: Partial<Draft>) {
  const draft = { ...readDraft(key), ...change }
  drafts.set(key, draft)
  writeStorageOrMemory(STORAGE_PREFIX + key, joined(draft.outgoing?.text ?? "", draft.text) || null)
  listeners.get(key)?.forEach((listener) => listener())
}

/** Join `added` to the draft, in front of it or after it. */
export function addToDraft(key: string, added: DraftMessage, place: "front" | "end") {
  const { text, files } = readDraft(key)
  updateDraft(key, place === "front"
    ? { text: joined(added.text, text), files: [...added.files, ...files] }
    : { text: joined(text, added.text), files: [...files, ...added.files] })
}

let lastSeed = ""

/** Put a link's `text` into the draft: after what the user typed there, in place of an earlier link's text left as it was. */
export function seedDraft(key: string, text: string) {
  const held = readDraft(key).text
  if (held.includes(text)) return
  updateDraft(key, { text: held && held !== lastSeed ? joined(held, text) : text })
  lastSeed = text
}

/** Send the draft unless one is on its way. A rejection of `send` puts the message back in front, with the reason. */
export async function submitDraft(key: string, send: (message: DraftMessage) => Promise<void>) {
  const { text, files, outgoing: earlier } = readDraft(key)
  if (earlier) return
  const outgoing: DraftMessage = { text: text.trim(), files }
  updateDraft(key, { ...NOTHING, outgoing, error: null })
  try {
    await send(outgoing)
    updateDraft(key, { outgoing: null })
  } catch (reason) {
    // Nothing went out: no view will paint what these wait for
    cancelInteraction("send")
    cancelInteraction("new_session")
    addToDraft(key, outgoing, "front")
    updateDraft(key, { outgoing: null, error: describeError(reason) })
  }
}

function subscribe(key: string, listener: () => void) {
  const held = listeners.get(key) ?? new Set()
  listeners.set(key, held.add(listener))
  return () => {
    held.delete(listener)
    if (held.size > 0) return
    listeners.delete(key)
    const draft = drafts.get(key)
    // Text alone is read from the device again
    if (draft && !draft.outgoing && !draft.error && draft.files.length === 0) drafts.delete(key)
  }
}

export function useDraft(key: string): Draft {
  const read = useCallback(() => readDraft(key), [key])
  return useSyncExternalStore(useCallback((listener) => subscribe(key, listener), [key]), read, read)
}
