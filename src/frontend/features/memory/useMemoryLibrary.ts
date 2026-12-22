// The Memory window's state over the host's user memory (memory-store's user_memory plugin, through the backend relay):
// the topic tree, the open topic, and hand edits written as the plugin's `TopicEdit`s in order, removals undoable.
"use client"

import { useCallback, useEffect, useRef, useState } from "react"
import { useUndoDelete } from "@/contexts/UndoDeleteContext"
import { editTopics, readTopic, topicTree } from "@/lib/client"
import type { EditResult, Topic, TopicEdit, TopicFact, TopicNode } from "@/lib/domain/memory"
import { errorMessage } from "@/lib/utils"
import { newestFirst, withTopic } from "@/features/memory/memoryUtils"

/** The `why` every hand edit records: the plugin keeps it with the change. */
export const WINDOW_EDIT_REASON = "Edited by the user in the Memory window"
/** Who a fact added here is shown as until the topic is read again; the backend records the same actor. */
const WINDOW_ACTOR = "user"

export type MemoryPage = Pick<Topic, "descriptor" | "facts">

const removeKey = (topic: string, id: string) => `memory-fact:${topic}:${id}`

/**
 * The topic tree and the open topic, with hand edits.
 *
 * - Edits show at once and are written in order, one batch at a time; once no write is pending the open topic, or the
 *   tree when none is open, is read again
 * - A removal waits out the undo window, undo brings the fact back; a read meanwhile keeps the fact hidden
 * - A failed edit (e.g. a `conflict` with a change made elsewhere) shows its message as the window's error
 */
export function useMemoryLibrary() {
  const { schedule, pending } = useUndoDelete()
  const [tree, setTree] = useState<TopicNode[] | null>(null)
  const [topic, setTopic] = useState<string | null>(null)
  const [storedPage, setPage] = useState<MemoryPage | null>(null)
  const [error, setError] = useState<string | null>(null)

  const openTopicPath = useRef<string | null>(null)
  const writes = useRef<Promise<unknown>>(Promise.resolve())
  const pendingWrites = useRef(0)
  // A fact added here is shown under a local id while its add is written; this maps it to the id the plugin gave it.
  const [storedIds] = useState(() => new Map<string, string>())
  const localIds = useRef(0)

  const loadTree = useCallback(async () => {
    try {
      const loaded = await topicTree()
      if (openTopicPath.current === null) setTree(loaded)
    } catch (e) {
      setError(errorMessage(e, "Failed to load memory"))
    }
  }, [])

  const loadTopic = useCallback(async (path: string) => {
    try {
      const read = await readTopic(path)
      if (openTopicPath.current === path) setPage({ descriptor: read.descriptor, facts: newestFirst(read.facts) })
    } catch (e) {
      if (openTopicPath.current === path) setError(errorMessage(e, "Failed to load memory"))
    }
  }, [])

  useEffect(() => {
    let isCancelled = false
    topicTree()
      .then((loaded) => { if (!isCancelled) setTree(loaded) })
      .catch((e) => { if (!isCancelled) setError(errorMessage(e, "Failed to load memory")) })
    return () => { isCancelled = true }
  }, [])

  /** Read again what is shown: the open topic, else the tree. */
  const reread = useCallback(() => {
    const path = openTopicPath.current
    return path === null ? loadTree() : loadTopic(path)
  }, [loadTree, loadTopic])

  const openTopic = useCallback((path: string) => {
    openTopicPath.current = path
    setPage(null)
    setTopic(path)
    void loadTopic(path)
  }, [loadTopic])

  /** Leave the open topic for the tree. */
  const back = useCallback(() => {
    openTopicPath.current = null
    setTopic(null)
    setPage(null)
    void loadTree()
  }, [loadTree])

  /** Queue a batch; `edits` is built when the batch runs, so local ids resolve to the ids stored meanwhile. Rejects when an edit fails. */
  const write = useCallback((edits: () => TopicEdit[], onResults?: (results: EditResult[]) => void): Promise<void> => {
    pendingWrites.current += 1
    const run = writes.current.then(async () => {
      const results = await editTopics(edits())
      onResults?.(results)
      const failed = results.find((result) => !result.ok)
      if (failed && !failed.ok) throw new Error(failed.message)
    }).finally(() => {
      pendingWrites.current -= 1
      if (pendingWrites.current === 0) void reread()
    })
    writes.current = run.catch(() => {})
    return run
  }, [reread])

  const reportError = useCallback((e: unknown) => setError(`Could not save memory: ${errorMessage(e, "unknown error")}`), [])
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

  const update = (id: string, text: string) => {
    if (!topic) return
    const seenText = storedPage?.facts.find((fact) => fact.id === id)?.text
    const at = new Date().toISOString()
    patchPage((page) => ({ ...page, facts: newestFirst(page.facts.map((fact) => fact.id === id ? { ...fact, text, at } : fact)) }))
    write(() => [{ op: "update", topic, id: storedId(id), text, why: WINDOW_EDIT_REASON, expect: seenText }]).catch(reportError)
  }

  const remove = (id: string) => {
    if (!topic) return
    patchPage((page) => ({ ...page, facts: page.facts.filter((fact) => fact.id !== id) }))
    schedule(removeKey(topic, id), "fact",
      () => write(() => [{ op: "remove", topic, id: storedId(id), why: WINDOW_EDIT_REASON }]),
      () => void loadTopic(topic))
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

  return { tree, topic, page, error, setError, openTopic, back, createTopic, add, update, remove, describe }
}
