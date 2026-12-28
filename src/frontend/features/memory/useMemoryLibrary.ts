// The state of a memory library: the topic tree, the open topic, and the user's hand edits to them.
"use client"

import { useCallback, useRef, useState } from "react"
import { useUndoDelete } from "@/contexts/UndoDeleteContext"
import type { EditResult, TopicEdit, TopicFact, TopicNode } from "@/lib/domain/memory"
import { useIsMounted } from "@/hooks/useIsMounted"
import { usePolling } from "@/hooks/usePolling"
import { useStore } from "@/hooks/useStore"
import { createStore } from "@/lib/store"
import { errorMessage } from "@/lib/utils"
import { newestFirst, withTopic } from "@/features/memory/memoryUtils"
import type { MemoryStoreSource } from "@/features/memory/snapMemoryView"

export const WINDOW_EDIT_REASON = "Edited by the user in the Memory window"

const REFRESH_MS = 10_000

type ShownFact = Pick<TopicFact, "id" | "text" | "at">

export interface MemoryPage {
  descriptor: string
  facts: ShownFact[]
}

const removeKey = (topic: string, id: string) => `memory-fact:${topic}:${id}`

/** Counts the batches written here, so the overview and an open topic show each other's changes. */
const changeCount = createStore(0)

// Outlives the page: leaving a topic is what commits an edit in it
export const writeError = createStore<string | null>(null)

/**
 * The page of `topic`, or the topic tree for null, with hand edits. A component keeps one topic for its life.
 *
 * - Edits show at once; a failed one is reported in `error`, also after its topic was left
 * - A removal is written once the time to undo it is over
 */
export function useMemoryLibrary(source: MemoryStoreSource, topic: string | null, isShown: boolean) {
  const { schedule, pending } = useUndoDelete()
  const [tree, setTree] = useState<TopicNode[] | null>(null)
  const [storedPage, setPage] = useState<MemoryPage | null>(null)
  const error = useStore(writeError)
  const [readError, setReadError] = useState<string | null>(null)

  const changes = useStore(changeCount)
  const writes = useRef<Promise<unknown>>(Promise.resolve())
  const pendingWrites = useRef(0)
  const writeCount = useRef(0)
  // From the local id an added fact is shown under to the id the plugin gave it
  const [storedIds] = useState(() => new Map<string, string>())
  const localIds = useRef(0)

  const isMounted = useIsMounted()
  const reread = useCallback(async () => {
    // A write under way, or begun while reading, reads again itself once it is through: this read may lack it
    if (pendingWrites.current > 0) return
    const writesBefore = writeCount.current
    const isWanted = () => isMounted.current && writeCount.current === writesBefore
    try {
      if (topic === null) {
        const loaded = await source.tree()
        if (isWanted()) setTree(loaded)
      } else {
        const read = await source.read(topic)
        if (isWanted()) setPage({ descriptor: read.descriptor, facts: newestFirst(read.facts) })
      }
      if (isMounted.current) setReadError(null)
    } catch (e) {
      if (isMounted.current) setReadError(errorMessage(e, "Failed to load memory"))
    }
  }, [source, topic, isMounted])
  usePolling(reread, { intervalMs: REFRESH_MS, active: isShown, refreshOnFocus: true, restartKey: changes })

  // `edits` is built when the batch runs, so local ids resolve to the ids stored meanwhile
  const write = useCallback((edits: () => TopicEdit[], onResults?: (results: EditResult[]) => void): Promise<void> => {
    pendingWrites.current += 1
    writeCount.current += 1
    const run = writes.current.then(async () => {
      if (!source.edit) throw new Error("This memory cannot be edited")
      const results = await source.edit(edits())
      onResults?.(results)
      const failed = results.find((result) => !result.ok)
      if (failed && !failed.ok) throw new Error(failed.message)
    }).finally(() => {
      pendingWrites.current -= 1
      if (pendingWrites.current === 0) changeCount.set(changeCount.get() + 1)
    })
    writes.current = run.catch(() => {})
    return run
  }, [source])

  const reportError = useCallback((e: unknown) => writeError.set(`Could not save memory: ${errorMessage(e, "unknown error")}`), [])
  const storedId = (id: string) => storedIds.get(id) ?? id
  const patchPage = (change: (page: MemoryPage) => MemoryPage) => setPage((current) => current && change(current))

  const createTopic = (path: string, descriptor: string) => {
    setTree((current) => current && withTopic(current, path, descriptor))
    write(() => [{ op: "create", topic: path, descriptor }]).catch(reportError)
  }

  const add = (text: string) => {
    if (!topic) return
    const at = new Date().toISOString()
    localIds.current += 1
    const localId = `local-${localIds.current}`
    patchPage((page) => ({ ...page, facts: [{ id: localId, text, at }, ...page.facts] }))
    write(() => [{ op: "add", topic, text, why: WINDOW_EDIT_REASON }], ([result]) => {
      if (result?.ok && result.id) storedIds.set(localId, result.id)
    }).catch(reportError)
  }

  /** Refused if the fact no longer reads `seenText`. */
  const update = (id: string, text: string, seenText: string) => {
    if (!topic) return
    const at = new Date().toISOString()
    patchPage((page) => ({ ...page, facts: newestFirst(page.facts.map((fact) => fact.id === id ? { ...fact, text, at } : fact)) }))
    write(() => [{ op: "update", topic, id: storedId(id), text, why: WINDOW_EDIT_REASON, expect: seenText }]).catch(reportError)
  }

  const remove = (id: string) => {
    if (!topic) return
    patchPage((page) => ({ ...page, facts: page.facts.filter((fact) => fact.id !== id) }))
    schedule(removeKey(topic, id), "fact",
      () => write(() => [{ op: "remove", topic, id: storedId(id), why: WINDOW_EDIT_REASON }]),
      () => void reread())
  }

  const describe = (descriptor: string) => {
    if (!topic) return
    patchPage((page) => ({ ...page, descriptor }))
    write(() => [{ op: "describe", topic, descriptor }]).catch(reportError)
  }

  // A read during a removal's undo window still has the fact
  const shownIds = (id: string) => [id, ...[...storedIds].filter(([, stored]) => stored === id).map(([shown]) => shown)]
  const isHidden = (fact: ShownFact) => topic !== null && shownIds(fact.id).some((id) => pending(removeKey(topic, id)))
  const page = storedPage?.facts.some(isHidden)
    ? { ...storedPage, facts: storedPage.facts.filter((fact) => !isHidden(fact)) }
    : storedPage

  const dismissError = () => { writeError.set(null); setReadError(null) }
  return { tree, page, error: error ?? readError, dismissError, createTopic, add, update, remove, describe }
}
