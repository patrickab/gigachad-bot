/**
 * The search hit a thread transcript is showing: the session picker sets it, the transcript scrolls to and paints it,
 * next/previous and clear change it. One at a time, for the thread it names.
 *
 * - `focusThreadSearchHit` sets it, `useThreadSearch` is the thread view's `search` prop (contract thread-tab-parts).
 *   Hits are the engine's (`GET /api/threads/search`): an item id, the hit's ordinal among that item's and a snippet. The
 *   transcript tags no text per item, so the hit's turn (`data-turn-key`) is painted and the ordinal counted across the
 *   turn's prompt and answers; a hit not found in the rendered text scrolls to its turn
 * - The thread view's search header is the hit bar (`SearchHitsBar`): next/previous step over the listed hits, wrapping;
 *   clear drops the focus, which removes the paint and the bar
 * - Enter / Shift+Enter step and Escape clears while the tab is active and a search is set, from the page body or the
 *   transcript only, never from an input, textarea, select, button or contenteditable element
 * - `seq` is new on every jump, so the transcript scrolls once per jump and not on every render
 */
import { createElement, useMemo, useRef, useSyncExternalStore } from "react"
import type { ConversationReveal } from "@/features/conversation/ConversationColumn"
import { currentRange, scrollToRange, useTextHighlights, type TextFinder, type TextHighlight } from "@/features/conversation/useTextHighlights"
import type { LiveThreadState, ThreadItem } from "@/lib/client"
import { useTabActive } from "@/contexts/TabContext"
import { useEventListener } from "@/hooks/useEventListener"
import { useThreadSelector } from "@/features/threads/useThread"
import { SearchHitsBar } from "./PiSearchBar"
import type { ThreadTranscriptSearch } from "./ThreadTranscript"

/** The attribute `ConversationColumn` tags each turn with. */
const TURN_KEY_ATTRIBUTE = "data-turn-key"

/** One engine search hit: the `ordinal`-th match inside item `itemId`. */
export interface ThreadSearchHit {
  itemId: string
  ordinal: number
  snippet: string
}

export interface ThreadSearchFocus {
  threadId: string
  query: string
  /** The thread's hits the search listed, `index` the one shown. */
  hits: ThreadSearchHit[]
  index: number
  seq: number
}

let threadFocus: ThreadSearchFocus | null = null
let seq = 0
const listeners = new Set<() => void>()

function notify(): void {
  for (const listener of listeners) listener()
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener)
  return () => { listeners.delete(listener) }
}

function publishThread(next: ThreadSearchFocus | null): void {
  threadFocus = next
  notify()
}

const sameThreadHit = (a: ThreadSearchHit, b: ThreadSearchHit) => a.itemId === b.itemId && a.ordinal === b.ordinal

/** Show `hit` of `threadId` for `query`; `listed` are the thread's hits the search listed. */
export function focusThreadSearchHit(threadId: string, query: string, hit: ThreadSearchHit, listed: readonly ThreadSearchHit[] = [hit]): void {
  const hits = listed.some((other) => sameThreadHit(other, hit)) ? [...listed] : [hit, ...listed]
  publishThread({ threadId, query, hits, index: hits.findIndex((other) => sameThreadHit(other, hit)), seq: ++seq })
}

/** The next (`1`) or previous (`-1`) hit of the shown thread, wrapping. */
export function stepThreadSearchHit(delta: 1 | -1): void {
  if (!threadFocus || threadFocus.hits.length === 0) return
  const count = threadFocus.hits.length
  publishThread({ ...threadFocus, index: (threadFocus.index + delta + count) % count, seq: ++seq })
}

export function clearThreadSearchHit(): void {
  if (threadFocus) publishThread(null)
}

/** The hit shown in `threadId`, null when the search is not on that thread. */
export function useThreadSearchFocus(threadId: string): ThreadSearchFocus | null {
  const current = useSyncExternalStore(subscribe, () => threadFocus, () => null)
  return current?.threadId === threadId ? current : null
}

/** Case-insensitive occurrences of the query, never overlapping. */
export function findQuery(query: string): TextFinder | null {
  const needle = query.trim().toLowerCase()
  if (!needle) return null
  return (text) => {
    const spans: { start: number; end: number }[] = []
    const haystack = text.toLowerCase()
    for (let start = haystack.indexOf(needle); start >= 0; start = haystack.indexOf(needle, start + needle.length)) {
      spans.push({ start, end: start + needle.length })
    }
    return spans
  }
}

/** The text of `item` the transcript shows as prose, the one a search hit's ordinal counts in. */
function shownText(item: ThreadItem): string {
  return item.kind === "user" || item.kind === "assistant" ? item.text : ""
}

/**
 * Where `hit` sits in the transcript of `items`: its turn's key (as the thread transcript keys turns: the prompt's item id,
 * `before-<first item id>` before the first prompt) and its ordinal among the query's matches in that turn. Null when absent.
 */
export function locateThreadHit(items: readonly ThreadItem[], hit: ThreadSearchHit, query: string): { turnKey: string; ordinal: number } | null {
  const find = findQuery(query)
  let turnKey: string | null = null
  let matchesBefore = 0
  for (const item of items) {
    if (item.kind === "user" || turnKey === null) {
      turnKey = item.kind === "user" ? item.itemId : `before-${item.itemId}`
      matchesBefore = 0
    }
    if (item.itemId === hit.itemId) return { turnKey, ordinal: matchesBefore + hit.ordinal }
    matchesBefore += find ? find(shownText(item)).length : 0
  }
  return null
}

const FIELD_SELECTOR = "input, textarea, select, button, [contenteditable]:not([contenteditable='false'])"

/** Whether a key pressed in `target` belongs to the search: the page body or the transcript, not a field or button. */
function isSearchKeyTarget(target: EventTarget | null, transcript: HTMLElement | null): boolean {
  if (!(target instanceof Element)) return true
  const isInPlace = target === document.body || (transcript?.contains(target) ?? false)
  return isInPlace && !target.closest(FIELD_SELECTOR)
}

const selectItems = (state: LiveThreadState) => state.thread.transcript.items

/** The thread view's `search`: jumps to and paints the hit `focusThreadSearchHit` set for `threadId`, with the hit bar as header. */
export function useThreadSearch(threadId: string): ThreadTranscriptSearch | undefined {
  const search = useThreadSearchFocus(threadId)
  const items = useThreadSelector(threadId, selectItems)
  const scrollRef = useRef<HTMLDivElement>(null)
  const hit = search?.hits[search.index]
  const location = search && hit ? locateThreadHit(items, hit, search.query) : null
  const turnKey = location?.turnKey
  const ordinal = location?.ordinal
  const query = search?.query
  const highlight = useMemo<TextHighlight | null>(() => (query === undefined ? null : {
    name: "pi-search",
    query,
    matcher: findQuery,
    attribute: TURN_KEY_ATTRIBUTE,
    current: turnKey === undefined || ordinal === undefined ? null : { value: turnKey, ordinal },
  }), [query, turnKey, ordinal])
  useTextHighlights(scrollRef, highlight)
  const tabActive = useTabActive()
  useEventListener("window", "keydown", (event) => {
    if (!isSearchKeyTarget(event.target, scrollRef.current)) return
    if (event.key === "Escape") clearThreadSearchHit()
    else if (event.key === "Enter") stepThreadSearchHit(event.shiftKey ? -1 : 1)
    else return
    event.preventDefault()
  }, { active: tabActive && search !== null })
  const searchSeq = search?.seq
  // Waits for the thread's items: nothing is loaded yet when a pick opens it
  const reveal = useMemo<ConversationReveal | null>(() => (highlight && turnKey !== undefined && searchSeq !== undefined ? {
    key: turnKey,
    seq: searchSeq,
    scroll: (root) => {
      const range = currentRange(root, highlight)
      if (!range) return false
      scrollToRange(root, range)
      return true
    },
  } : null), [highlight, turnKey, searchSeq])
  const hitIndex = search?.index
  const hitCount = search?.hits.length
  const header = useMemo(() => (hitIndex === undefined || hitCount === undefined ? undefined : createElement(SearchHitsBar, {
    index: hitIndex,
    count: hitCount,
    onStep: stepThreadSearchHit,
    onClear: clearThreadSearchHit,
  })), [hitIndex, hitCount])
  return useMemo(() => ({ reveal, scrollRef, header }), [reveal, header])
}
