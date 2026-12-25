// The comments waiting to be sent, per recipient (a composer's draft key, a document's chat): they survive a reload.
// - One recipient may hold comments on several documents; a surface shows those of its own document, the tray all of them
// - `takeComments` hands them to a composer's message and puts them back when it fails. A bar's send, which may wait long
//   for a chat to open, leaves them here until the agent has them (`removeSentComments`), so closing the page loses none
"use client"

import { useSyncExternalStore } from "react"
import { readStorageOrMemory, writeStorageOrMemory } from "@/lib/storage"
import type { PassageComment } from "./passage"

const STORAGE_PREFIX = "gigachad:comments:"
const NO_COMMENTS: readonly PassageComment[] = []
const byRecipient = new Map<string, readonly PassageComment[]>()
const listeners = new Set<() => void>()

function isComment(value: unknown): value is PassageComment {
  const comment = value as Partial<PassageComment> | null
  return typeof comment?.id === "string" && typeof comment.note === "string" && typeof comment.text === "string"
    && typeof comment.document?.key === "string" && typeof comment.anchor?.quote === "string"
}

function parse(raw: string | null): readonly PassageComment[] {
  if (raw === null) return NO_COMMENTS
  try {
    const parsed: unknown = JSON.parse(raw)
    return Array.isArray(parsed) ? parsed.filter(isComment) : NO_COMMENTS
  } catch {
    return NO_COMMENTS
  }
}

export function commentsFor(recipient: string): readonly PassageComment[] {
  let comments = byRecipient.get(recipient)
  if (!comments) {
    comments = parse(readStorageOrMemory(STORAGE_PREFIX + recipient))
    byRecipient.set(recipient, comments)
  }
  return comments
}

function setComments(recipient: string, comments: readonly PassageComment[]) {
  byRecipient.set(recipient, comments.length === 0 ? NO_COMMENTS : comments)
  writeStorageOrMemory(STORAGE_PREFIX + recipient, comments.length === 0 ? null : JSON.stringify(comments))
  for (const listener of listeners) listener()
}

export function addComment(recipient: string, comment: Omit<PassageComment, "id">): string {
  const id = crypto.randomUUID()
  setComments(recipient, [...commentsFor(recipient), { ...comment, id }])
  return id
}

export function updateComment(recipient: string, id: string, change: Partial<Omit<PassageComment, "id">>) {
  setComments(recipient, commentsFor(recipient).map((comment) => comment.id === id ? { ...comment, ...change } : comment))
}

export function removeComment(recipient: string, id: string) {
  setComments(recipient, commentsFor(recipient).filter((comment) => comment.id !== id))
}

/** Takes `sent` out once the agent has them; a note rewritten meanwhile stays, the agent has not seen it. */
export function removeSentComments(recipient: string, sent: readonly PassageComment[]) {
  const notes = new Map(sent.map(({ id, note }) => [id, note]))
  setComments(recipient, commentsFor(recipient).filter(({ id, note }) => notes.get(id) !== note))
}

/** Takes every comment of `recipient`; `restore` puts them back before those written since. */
export function takeComments(recipient: string): { comments: readonly PassageComment[]; restore: () => void } {
  const comments = commentsFor(recipient)
  if (comments.length > 0) setComments(recipient, NO_COMMENTS)
  return { comments, restore: () => { restoreComments(recipient, comments) } }
}

/** Puts `comments` back before those written since; one that is there again already is not doubled. */
export function restoreComments(recipient: string, comments: readonly PassageComment[]) {
  const present = new Set(commentsFor(recipient).map(({ id }) => id))
  const missing = comments.filter(({ id }) => !present.has(id))
  if (missing.length > 0) setComments(recipient, [...missing, ...commentsFor(recipient)])
}

export function clearComments(recipient: string) {
  if (commentsFor(recipient).length > 0) setComments(recipient, NO_COMMENTS)
}

export function moveComments(from: string, to: string) {
  const moved = commentsFor(from)
  if (from === to || moved.length === 0) return
  setComments(to, [...commentsFor(to), ...moved])
  setComments(from, NO_COMMENTS)
}

const DOCUMENT = "document:"

/** Every recipient with waiting comments, those no surface has read since the page loaded included. */
function recipients(): string[] {
  const stored = new Set(byRecipient.keys())
  try {
    for (let index = 0; index < localStorage.length; index++) {
      const key = localStorage.key(index)
      if (key?.startsWith(STORAGE_PREFIX)) stored.add(key.slice(STORAGE_PREFIX.length))
    }
  } catch {
    // Unavailable: what this page holds is all there is
  }
  return [...stored]
}

/** Lets waiting comments follow their files: `relocated` answers a path's new one, or the same path. */
export function relocateComments(relocated: (path: string) => string) {
  for (const recipient of recipients()) {
    const comments = commentsFor(recipient)
    if (comments.length === 0) continue
    const followed = comments.map((comment) => {
      const { key, name } = comment.document
      const to = relocated(key)
      return to === key ? comment : { ...comment, document: { ...comment.document, key: to, name: name.replaceAll(key, to) } }
    })
    if (followed.some((comment, index) => comment !== comments[index])) setComments(recipient, followed)
    if (recipient.startsWith(DOCUMENT)) moveComments(recipient, DOCUMENT + relocated(recipient.slice(DOCUMENT.length)))
  }
}

function subscribe(listener: () => void) {
  listeners.add(listener)
  return () => { listeners.delete(listener) }
}

export function useComments(recipient: string): readonly PassageComment[] {
  return useSyncExternalStore(subscribe, () => commentsFor(recipient), () => NO_COMMENTS)
}
