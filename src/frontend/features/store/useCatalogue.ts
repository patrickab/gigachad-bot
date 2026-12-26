// The loaded pages of one store tab's search: first page, loading more, and repeating the search after something changed.
// - One request runs at a time: a newer one aborts it, and the answer of an aborted one is dropped
// - A repeated search loads as many pages as were asked for and swaps them in together, so the list never shrinks meanwhile
"use client"

import { useCallback, useEffect, useRef, useState } from "react"
import { describeError } from "@/lib/utils"
import type { StoreEntry, StoreTab } from "./defineStoreTab"

interface LoadedPages {
  entries: StoreEntry[]
  pageCount: number
  nextCursor: string | null
  total?: number
  /** The latest page's that had one. */
  notice?: string
}

const NO_PAGES: LoadedPages = { entries: [], pageCount: 0, nextCursor: null }

/** Continue after `loaded` until `pageTarget` pages are there or the catalogue ends. */
async function loadPages(search: StoreTab["search"], request: { query: string; filter?: string; signal: AbortSignal }, loaded: LoadedPages, pageTarget: number): Promise<LoadedPages> {
  const hasMore = loaded.pageCount === 0 || loaded.nextCursor !== null
  if (loaded.pageCount >= pageTarget || !hasMore) return loaded

  const page = await search({ ...request, cursor: loaded.nextCursor ?? undefined })
  request.signal.throwIfAborted()
  // A catalogue that moved between two pages repeats entries
  const knownIds = new Set(loaded.entries.map((entry) => entry.id))
  const newEntries = page.entries.filter((entry) => !knownIds.has(entry.id))
  const extended = {
    entries: [...loaded.entries, ...newEntries],
    pageCount: loaded.pageCount + 1,
    nextCursor: page.nextCursor,
    total: page.total,
    notice: page.notice ?? loaded.notice,
  }
  return loadPages(search, request, extended, pageTarget)
}

type Load = (from: LoadedPages, pageTarget: number) => void

/**
 * What `search` answers for `query` and `filter`, null until the first answer or error is in.
 *
 * - `error` stands beside the entries loaded before it
 * - `refresh` keeps its identity and always repeats the search shown now, also when an earlier entry's action calls it late
 */
export function useCatalogue(search: StoreTab["search"], query: string, filter: string | undefined) {
  const [answer, setAnswer] = useState<{ load: Load; pages: LoadedPages; error: string | null } | null>(null)
  const [isUpdating, setIsUpdating] = useState(false)
  const controller = useRef<AbortController | null>(null)
  const progress = useRef({ pages: NO_PAGES, pageTarget: 1 })
  const currentLoad = useRef<Load | null>(null)

  const load: Load = useCallback(function load(from, pageTarget) {
    controller.current?.abort()
    controller.current = new AbortController()
    const { signal } = controller.current
    progress.current.pageTarget = pageTarget
    const settle = (pages: LoadedPages, error: string | null) => {
      if (signal.aborted) return
      progress.current.pages = pages
      setAnswer({ load, pages, error })
      setIsUpdating(false)
    }
    loadPages(search, { query, filter, signal }, from, pageTarget).then(
      (pages) => settle(pages, null),
      (cause: unknown) => settle(progress.current.pages, describeError(cause)),
    )
  }, [search, query, filter])

  useEffect(() => {
    progress.current = { pages: NO_PAGES, pageTarget: 1 }
    currentLoad.current = load
    load(NO_PAGES, 1)
    return () => {
      currentLoad.current = null
      controller.current?.abort()
    }
  }, [load])

  const refresh = useCallback(() => {
    if (!currentLoad.current) return
    setIsUpdating(true)
    currentLoad.current(NO_PAGES, progress.current.pageTarget)
  }, [])

  const loadMore = useCallback(() => {
    const { pages } = progress.current
    setIsUpdating(true)
    currentLoad.current?.(pages, pages.pageCount + 1)
  }, [])

  // An answer to an earlier search or filter counts as none
  const current = answer?.load === load ? answer : null
  const catalogue = current && {
    entries: current.pages.entries,
    total: current.pages.total,
    notice: current.pages.notice,
    hasMore: current.pages.nextCursor !== null,
    error: current.error,
  }
  return { catalogue, isUpdating, refresh, loadMore }
}
