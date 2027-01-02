// Stores for what the user typed or attached but did not send yet, one value per draft key, kept in `localStorage` and shared by every browser tab.
"use client"

import { useEffect, useId, useSyncExternalStore } from "react"
import { scheduleFrame } from "@/lib/client"
import { readStorageOrMemory, writeStorageOrMemory } from "@/lib/storage"

const IN_MEMORY_PREFIX = "\0memory:"
const isInMemory = (key: string) => key.startsWith(IN_MEMORY_PREFIX)

interface DraftFormat<Value> {
  storagePrefix: string
  /** What a key without a stored value holds. */
  empty: Value
  isEmpty: (value: Value) => boolean
  /** Answers `empty` for text it cannot read. */
  parse: (stored: string) => Value
  serialize: (value: Value) => string
}

export interface DraftStore<Value> {
  empty: Value
  read: (key: string) => Value
  /** An empty value removes the stored one. */
  write: (key: string, value: Value) => void
  /** `write` for typing: `read` answers the value at once, subscribers hear of it with the next frame, once for all keys typed until then. */
  writeTyped: (key: string, value: Value) => void
  subscribe: (listener: () => void) => () => void
}

/** A store under `format.storagePrefix`; a value `localStorage` refuses stays in this tab's memory. */
export function createDraftStore<Value>({ storagePrefix, empty, isEmpty, parse, serialize }: DraftFormat<Value>): DraftStore<Value> {
  const inMemory = new Map<string, Value>()
  // `useSyncExternalStore` needs the same object for the same stored text
  const lastParsed = new Map<string, { stored: string; value: Value }>()
  const listeners = new Set<() => void>()

  const read = (key: string): Value => {
    if (isInMemory(key)) return inMemory.get(key) ?? empty
    const stored = readStorageOrMemory(storagePrefix + key)
    if (stored === null) return empty
    const last = lastParsed.get(key)
    if (last?.stored === stored) return last.value
    const value = parse(stored)
    lastParsed.set(key, { stored, value })
    return value
  }

  const notify = () => {
    for (const listener of listeners) listener()
  }

  let cancelFrame: (() => void) | null = null
  const notifyWithNextFrame = () => {
    cancelFrame ??= scheduleFrame(() => {
      cancelFrame = null
      notify()
    })
  }

  const store = (key: string, value: Value) => {
    const isRemoval = isEmpty(value)
    if (isInMemory(key)) {
      if (isRemoval) inMemory.delete(key)
      else inMemory.set(key, value)
    } else {
      writeStorageOrMemory(storagePrefix + key, isRemoval ? null : serialize(value))
      if (isRemoval) lastParsed.delete(key)
    }
  }

  const write = (key: string, value: Value) => {
    store(key, value)
    notify()
  }

  const writeTyped = (key: string, value: Value) => {
    store(key, value)
    notifyWithNextFrame()
  }

  const subscribe = (listener: () => void) => {
    listeners.add(listener)
    window.addEventListener("storage", listener)
    return () => {
      listeners.delete(listener)
      if (listeners.size === 0) {
        cancelFrame?.()
        cancelFrame = null
      }
      window.removeEventListener("storage", listener)
    }
  }

  return { empty, read, write, writeTyped, subscribe }
}

export function createTextDraftStore(storagePrefix: string): DraftStore<string> {
  return createDraftStore({
    storagePrefix,
    empty: "",
    isEmpty: (text) => text === "",
    parse: (stored) => stored,
    serialize: (text) => text,
  })
}

/** The unsent texts of the desktop, by draft key. */
export const textDrafts = createTextDraftStore("gigachad:draft:")

/** The phone's composers keep their unsent texts under this prefix. */
export const PHONE_DRAFT_PREFIX = "mobile-draft:"

/** Empty the draft of `key` once `sent` went out, unless it was changed meanwhile. */
export function dropSentDraft(store: DraftStore<string>, key: string, sent: string): void {
  if (store.read(key) === sent) store.write(key, "")
}

/** The value of `draftKey` in `store` and the key to write it under; null keeps it in memory until the component unmounts. */
export function useDraftValue<Value>(store: DraftStore<Value>, draftKey: string | null): { key: string; value: Value } {
  const instanceId = useId()
  const key = draftKey ?? `${IN_MEMORY_PREFIX}${instanceId}`
  const value = useSyncExternalStore(store.subscribe, () => store.read(key), () => store.empty)

  useEffect(() => {
    if (!isInMemory(key)) return
    return () => store.write(key, store.empty)
  }, [store, key])

  return { key, value }
}
