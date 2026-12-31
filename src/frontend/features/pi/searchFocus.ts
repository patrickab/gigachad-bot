// The search hit shown in a thread's transcript, one at a time for the whole app: picked in a search, scrolled to and painted in the
// transcript, stepped with Enter and Shift+Enter and cleared with Escape.
import { createElement, useCallback, useEffect, useMemo, useRef, useSyncExternalStore } from "react"
import { scrollToTurn, type ConversationReveal } from "@/features/conversation/ConversationColumn"
import { currentRange, scrollToRange, useTextHighlights, type TextFinder, type TextHighlight } from "@/features/conversation/useTextHighlights"
import { liveThread, type LiveThreadState, type ThreadItem } from "@/lib/client"
import { useIsOwnKeyTarget } from "@/contexts/KeyScope"
import { useReadTabActive } from "@/contexts/TabContext"
import { useEventListener } from "@/hooks/useEventListener"
import { splitSkill } from "@/features/threads/skillText"
import { threadTurnKey } from "@/lib/domain/threads"
import { useThreadSelector } from "@/features/threads/useThread"
import { SearchHitsBar } from "./PiSearchBar"
import type { ThreadTranscriptSearch } from "./ThreadTranscript"

const TURN_KEY_ATTRIBUTE = "data-turn-key"

/** The `ordinal`-th match in the whole text of item `itemId`, the skill file it opens with included. */
export interface ThreadSearchHit {
  itemId: string | null
  ordinal: number
  snippet: string
}

export interface ThreadSearchFocus {
  threadId: string
  query: string
  /** The thread's hits known when the shown one, at `index`, was picked or stepped to. */
  hits: ThreadSearchHit[]
  index: number
  /** New on every jump, so the transcript scrolls once per jump. */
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

/** Shows `hit` in thread `threadId`; `listed` are the thread's known hits. */
export function focusThreadSearchHit(threadId: string, query: string, hit: ThreadSearchHit, listed: readonly ThreadSearchHit[] = [hit]): void {
  const hits = listed.some((other) => sameThreadHit(other, hit)) ? [...listed] : [hit, ...listed]
  publishThread({ threadId, query, hits, index: hits.findIndex((other) => sameThreadHit(other, hit)), seq: ++seq })
}

/** The next (`1`) or previous (`-1`) known hit of the shown thread, wrapping. */
export function stepThreadSearchHit(delta: 1 | -1): void {
  if (!threadFocus || threadFocus.hits.length === 0) return
  const count = threadFocus.hits.length
  publishThread({ ...threadFocus, index: (threadFocus.index + delta + count) % count, seq: ++seq })
}

export function clearThreadSearchHit(): void {
  if (threadFocus) publishThread(null)
}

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

/** Counts the matches in `item`: those in the skill file it opens with are `hidden`, as the transcript folds it away. */
function countMatches(item: ThreadItem, find: TextFinder): { hidden: number; shown: number } {
  if (item.kind === "assistant") return { hidden: 0, shown: find(item.text).length }
  if (item.kind !== "user") return { hidden: 0, shown: 0 }
  const { skill, text } = splitSkill(item.text)
  return { hidden: skill ? find(skill.raw).length : 0, shown: find(text).length }
}

interface ThreadMatch {
  hit: ThreadSearchHit
  isShown: boolean
}

function threadMatches(items: readonly ThreadItem[], query: string): ThreadMatch[] {
  const find = findQuery(query)
  if (!find) return []
  return items.flatMap((item) => {
    const { hidden, shown } = countMatches(item, find)
    return Array.from({ length: hidden + shown }, (_, ordinal) => ({
      hit: { itemId: item.itemId, ordinal, snippet: "" },
      isShown: ordinal >= hidden,
    }))
  })
}

/** The next (`1`) or previous (`-1`) shown match from `hit`, wrapping; null when none is shown. */
function neighbouringHit(matches: readonly ThreadMatch[], hit: ThreadSearchHit, delta: 1 | -1): ThreadSearchHit | null {
  const position = matches.findIndex((match) => sameThreadHit(match.hit, hit))
  const isShownHit = ({ isShown }: ThreadMatch) => isShown
  const neighbour = delta === 1
    ? matches.slice(position + 1).find(isShownHit) ?? matches.find(isShownHit)
    : matches.slice(0, Math.max(position, 0)).findLast(isShownHit) ?? matches.findLast(isShownHit)
  return neighbour?.hit ?? null
}

/**
 * The turn of `items` that holds `hit`, and the hit's ordinal among the query's shown matches in that turn: null for a hidden
 * match. Null when the hit is absent.
 */
export function locateThreadHit(items: readonly ThreadItem[], hit: ThreadSearchHit, query: string): { turnKey: string; ordinal: number | null } | null {
  const find = findQuery(query)
  let turnKey: string | null = null
  let matchesBefore = 0
  for (const item of items) {
    if (item.kind === "user" || turnKey === null) {
      turnKey = threadTurnKey(item)
      matchesBefore = 0
    }
    const { hidden, shown } = find ? countMatches(item, find) : { hidden: 0, shown: 0 }
    if (item.itemId === hit.itemId) {
      const isHidden = hit.ordinal < hidden
      return { turnKey, ordinal: isHidden ? null : matchesBefore + hit.ordinal - hidden }
    }
    matchesBefore += shown
  }
  return null
}

const FIELD_SELECTOR = "input, textarea, select, button, [contenteditable]:not([contenteditable='false'])"

/** Whether a key pressed in `target` steps the search: in the page body or the transcript, but in no field or button. */
function isSearchKeyTarget(target: EventTarget | null, transcript: HTMLElement | null): boolean {
  if (!(target instanceof Element)) return true
  const isInPlace = target === document.body || (transcript?.contains(target) ?? false)
  return isInPlace && !target.closest(FIELD_SELECTOR)
}

const selectItems = (state: LiveThreadState) => state.thread.transcript.items
const selectHasEarlier = (state: LiveThreadState) => state.isLoaded && state.thread.earlier !== null

/** Jumps to and paints the hit shown in `threadId`; `header` is the bar over its hits. */
export function useThreadSearch(threadId: string): ThreadTranscriptSearch | undefined {
  const search = useThreadSearchFocus(threadId)
  const items = useThreadSelector(threadId, selectItems)
  // The hits are counted in the loaded items, as the engine lists only a thread's first match
  const isMissingItems = useThreadSelector(threadId, selectHasEarlier) && search !== null
  useEffect(() => {
    if (isMissingItems) void liveThread(threadId).loadEarlier()
  }, [isMissingItems, threadId])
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
    current: turnKey === undefined || ordinal === undefined || ordinal === null ? null : { value: turnKey, ordinal },
  }), [query, turnKey, ordinal])
  useTextHighlights(scrollRef, highlight)
  const isLoaded = items.length > 0
  const matches = useMemo(() => (query === undefined ? [] : threadMatches(items, query)), [items, query])
  const shownHits = useMemo(() => matches.filter(({ isShown }) => isShown).map((match) => match.hit), [matches])
  const step = useCallback((delta: 1 | -1) => {
    if (!hit || query === undefined) return
    if (!isLoaded) return stepThreadSearchHit(delta)
    // Without a shown match the picked one is jumped to again
    focusThreadSearchHit(threadId, query, neighbouringHit(matches, hit, delta) ?? hit, shownHits)
  }, [threadId, query, hit, isLoaded, matches, shownHits])
  const readIsTabActive = useReadTabActive()
  const isOwnKeyTarget = useIsOwnKeyTarget()
  useEventListener("window", "keydown", (event) => {
    if (!readIsTabActive() || !isOwnKeyTarget(event.target) || !isSearchKeyTarget(event.target, scrollRef.current)) return
    if (event.key === "Escape") clearThreadSearchHit()
    else if (event.key === "Enter") step(event.shiftKey ? -1 : 1)
    else return
    event.preventDefault()
  }, { active: search !== null })
  const searchSeq = search?.seq
  // Waits for the thread's items: nothing is loaded yet when a pick opens it
  const reveal = useMemo<ConversationReveal | null>(() => (highlight && turnKey !== undefined && searchSeq !== undefined ? {
    key: turnKey,
    seq: searchSeq,
    scroll: (root) => {
      const range = currentRange(root, highlight)
      if (!range) return scrollToTurn(root, turnKey)
      scrollToRange(root, range)
      return true
    },
  } : null), [highlight, turnKey, searchSeq])
  const hits = isLoaded ? shownHits : search?.hits
  const hitIndex = hit && hits ? hits.findIndex((other) => sameThreadHit(other, hit)) : -1
  const hitCount = search ? hits?.length : undefined
  const header = useMemo(() => (hitCount === undefined ? undefined : createElement(SearchHitsBar, {
    index: hitIndex < 0 ? null : hitIndex,
    count: hitCount,
    onStep: step,
    onClear: clearThreadSearchHit,
  })), [hitIndex, hitCount, step])
  return useMemo(() => ({ reveal, scrollRef, header }), [reveal, header])
}
