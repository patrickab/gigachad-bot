// The state of a memory library over the memory-store plugin behind its source (snapMemoryView.tsx):
// the topic tree, the open topic, and hand edits written as the plugin's `TopicEdit`s in order, removals undoable.
"use client"

import { useCallback, useRef, useState } from "react"
import { useUndoDelete } from "@/contexts/UndoDeleteContext"
import type { EditResult, Topic, TopicEdit, TopicFact, TopicNode } from "@/lib/domain/memory"
import { useIsMounted } from "@/hooks/useIsMounted"
import { usePolling } from "@/hooks/usePolling"
import { useStore } from "@/hooks/useStore"
import { createStore } from "@/lib/store"
import { errorMessage } from "@/lib/utils"
import { newestFirst, withTopic } from "@/features/memory/memoryUtils"
import type { MemoryStoreSource } from "@/features/memory/snapMemoryView"

/** The `why` every hand edit records: the plugin keeps it with the change. */
export const WINDOW_EDIT_REASON = "Edited by the user in the Memory window"
/** Who a fact added here is shown as until the topic is read again; the backend records the same actor. */
const WINDOW_ACTOR = "user"

/** What agents save meanwhile shows without a reload. */
const REFRESH_MS = 10_000

export type MemoryPage = Pick<Topic, "descriptor" | "facts">

const removeKey = (topic: string, id: string) => `memory-fact:${topic}:${id}`

/** Counts the batches written here, so the overview and an open topic show each other's changes. */
const changeCount = createStore(0)

/** Why the last write failed, until dismissed. Outlives the page: leaving a topic is what commits an edit in it. */
export const writeError = createStore<string | null>(null)

/**
 * The page of `topic`, or the topic tree for null, with hand edits. A component shows one topic for its life.
 *
 * - Read again every few seconds while `isShown`, as agents write too
 * - Edits show at once and are written in order, one batch at a time; once no write is pending every
 *   open library is read again
 * - A removal waits out the undo window, undo brings the fact back; a read meanwhile keeps the fact hidden
 * - A failed edit (e.g. a `conflict` with a change made elsewhere) shows its message in every open library, also once its topic was left
 */
export function useMemoryLibrary(source: MemoryStoreSource, topic: string | null, isShown: boolean) {
  const { schedule, pending } = useUndoDelete()
  const [tree, setTree] = useState<TopicNode[] | null>(null)
  const [storedPage, setPage] = useState<MemoryPage | null>(null)
  const error = useStore(writeError)
  /** Why it could not be read, until the next good read. */
  const [readError, setReadError] = useState<string | null>(null)

  const changes = useStore(changeCount)
  const writes = useRef<Promise<unknown>>(Promise.resolve())
  const pendingWrites = useRef(0)
  const writeCount = useRef(0)
  // A fact added here is shown under a local id while its add is written; this maps it to the id the plugin gave it.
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

  /** Queue a batch; `edits` is built when the batch runs, so local ids resolve to the ids stored meanwhile. Rejects when an edit fails. */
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
    const shown: TopicFact = { id: localId, text, at, by: WINDOW_ACTOR, why: WINDOW_EDIT_REASON }
    patchPage((page) => ({ ...page, facts: [shown, ...page.facts] }))
    write(() => [{ op: "add", topic, text, why: WINDOW_EDIT_REASON }], ([result]) => {
      if (result?.ok && result.id) storedIds.set(localId, result.id)
    }).catch(reportError)
  }

  /** `seenText` is what the user changed: if somebody else changed the fact since, the edit is refused. */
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

  // A read during a removal's undo window (e.g. after another edit) still has the fact; it stays hidden until undone.
  const shownIds = (id: string) => [id, ...[...storedIds].filter(([, stored]) => stored === id).map(([shown]) => shown)]
  const isHidden = (fact: TopicFact) => topic !== null && shownIds(fact.id).some((id) => pending(removeKey(topic, id)))
  const page = storedPage?.facts.some(isHidden)
    ? { ...storedPage, facts: storedPage.facts.filter((fact) => !isHidden(fact)) }
    : storedPage

  const dismissError = () => { writeError.set(null); setReadError(null) }
  return { tree, page, error: error ?? readError, dismissError, createTopic, add, update, remove, describe }
}
