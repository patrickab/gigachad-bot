// Stores for what a composer holds unsent, one value per conversation, kept in `localStorage` and shared by every browser tab.
"use client"

import { useEffect, useId, useSyncExternalStore } from "react"
import { readStorageOrMemory, writeStorageOrMemory } from "@/lib/storage"

const IN_MEMORY_PREFIX = "\0memory:"
const isInMemory = (key: string) => key.startsWith(IN_MEMORY_PREFIX)

interface DraftFormat<Value> {
  storagePrefix: string
  /** What a conversation without a stored value holds. */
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

  const write = (key: string, value: Value) => {
    const isRemoval = isEmpty(value)
    if (isInMemory(key)) {
      if (isRemoval) inMemory.delete(key)
      else inMemory.set(key, value)
    } else {
      writeStorageOrMemory(storagePrefix + key, isRemoval ? null : serialize(value))
      if (isRemoval) lastParsed.delete(key)
    }
    for (const listener of listeners) listener()
  }

  const subscribe = (listener: () => void) => {
    listeners.add(listener)
    window.addEventListener("storage", listener)
    return () => {
      listeners.delete(listener)
      window.removeEventListener("storage", listener)
    }
  }

  return { empty, read, write, subscribe }
}

/** The value of `draftKey` in `store` and the key to write it under; null keeps it in memory until the composer unmounts. */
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
