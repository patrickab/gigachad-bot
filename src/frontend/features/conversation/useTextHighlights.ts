/** Finds, paints and scrolls to a query's hits in the texts of a conversation. */
"use client"

import { useEffect, type RefObject } from "react"

/** Where a query matches in one text: its spans in text order, never overlapping. */
export type TextFinder = (text: string) => readonly { start: number; end: number }[]
/** Null for a query with nothing to find. Must be a module-level function: an effect keys on it. */
export type TextMatcher = (query: string) => TextFinder | null

/** A query painted in a conversation: every hit in the tagged texts, the shown one apart. */
export interface TextHighlight {
  /** Highlight names, styled in `globals.css`: `name` for every hit, `${name}-current` for the shown one. */
  name: string
  query: string
  matcher: TextMatcher
  /** Attribute tagging the elements to search; its value names a text. */
  attribute: string
  /** The shown hit: the `ordinal`-th hit in the elements whose `attribute` is `value`, together in document order. */
  current: { value: string; ordinal: number } | null
}

// Streaming and re-renders replace text nodes: repaint at most this often
const PAINT_DELAY_MS = 150
// Rendered text the stored text does not hold: code headers' buttons, a table of contents, and KaTeX, which paints math twice
const NOT_MESSAGE_TEXT = "button, nav, .katex"

/** Null in a browser without CSS Custom Highlights: hits are then not painted, jumping to one still works. */
function highlightRegistry(): HighlightRegistry | null {
  return typeof CSS !== "undefined" && "highlights" in CSS && typeof Highlight !== "undefined" ? CSS.highlights : null
}

/** Every hit inside `element` in text order, matched per text node; a hit's index is its ordinal. */
// The store counts raw markdown, so link targets or formatted phrases shift later ordinals and a jump lands near its hit
export function elementHits(element: Element, find: TextFinder): Range[] {
  const ranges: Range[] = []
  const walker = document.createTreeWalker(element, NodeFilter.SHOW_TEXT, {
    acceptNode: (node) => (node.parentElement?.closest(NOT_MESSAGE_TEXT) ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT),
  })
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    for (const span of find(node.nodeValue ?? "")) {
      const range = document.createRange()
      range.setStart(node, span.start)
      range.setEnd(node, span.end)
      ranges.push(range)
    }
  }
  return ranges
}

/** In document order. */
export function taggedElements(container: Element, attribute: string, value: string): Element[] {
  return [...container.querySelectorAll(`[${attribute}]`)].filter((element) => element.getAttribute(attribute) === value)
}

/** The shown hit's range, null when its text is not rendered the way the store counted it. */
export function currentRange(container: Element, highlight: TextHighlight): Range | null {
  const find = highlight.matcher(highlight.query)
  const { current } = highlight
  if (!find || !current) return null
  return taggedElements(container, highlight.attribute, current.value).flatMap((element) => elementHits(element, find))[current.ordinal] ?? null
}

/** Paints every hit in the texts mounted in `container`, the shown one apart, repainted as they change; the DOM stays untouched. */
export function useTextHighlights(container: RefObject<HTMLElement | null>, highlight: TextHighlight | null): void {
  const name = highlight?.name
  const query = highlight?.query
  const matcher = highlight?.matcher
  const attribute = highlight?.attribute
  const value = highlight?.current?.value
  const ordinal = highlight?.current?.ordinal
  useEffect(() => {
    const element = container.current
    const registry = highlightRegistry()
    const find = query && matcher ? matcher(query) : null
    if (!element || !registry || !find || name === undefined || attribute === undefined) return
    const currentName = `${name}-current`
    let timer: ReturnType<typeof setTimeout> | undefined
    const paint = () => {
      timer = undefined
      const all = new Highlight()
      for (const text of element.querySelectorAll(`[${attribute}]`)) for (const range of elementHits(text, find)) all.add(range)
      registry.set(name, all)
      const range = value === undefined || ordinal === undefined ? undefined : taggedElements(element, attribute, value).flatMap((text) => elementHits(text, find))[ordinal]
      if (range) registry.set(currentName, new Highlight(range))
      else registry.delete(currentName)
    }
    const schedule = () => { timer ??= setTimeout(paint, PAINT_DELAY_MS) }
    paint()
    const observer = new MutationObserver(schedule)
    observer.observe(element, { childList: true, subtree: true, characterData: true })
    return () => {
      observer.disconnect()
      clearTimeout(timer)
      registry.delete(name)
      registry.delete(currentName)
    }
  }, [container, name, query, matcher, attribute, value, ordinal])
}

/** Scrolls `root` so `range` sits in its middle. */
// Instant: a smooth scroll would race the sentinel that loads an earlier page
export function scrollToRange(root: HTMLElement, range: Range): void {
  range.startContainer.parentElement?.scrollIntoView({ block: "center", behavior: "instant" })
  const rect = range.getBoundingClientRect()
  const view = root.getBoundingClientRect()
  root.scrollTo({ top: root.scrollTop + rect.top + rect.height / 2 - (view.top + view.height / 2), behavior: "instant" })
}
