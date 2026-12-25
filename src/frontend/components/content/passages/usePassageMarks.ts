// Highlights the commented passages of a container with the CSS Custom Highlight API: the content's DOM stays as it is, so
// marks follow scrolling, zoom and streaming, and React never meets a node it did not make.
// - One registry entry per kind for the whole page; every container adds and removes only its own ranges
// - A changed content is searched again in the next frame, then at most every `SEARCH_PAUSE_MS`: a reply streaming into a long
//   conversation changes it on every frame, and the marks in the text it leaves alone stay right meanwhile
"use client"

import { useEffect, useEffectEvent, useState } from "react"
import { locate, textHash, type PassageComment } from "./passage"
import { rangeAt, shownText } from "./shownText"

export const MARK = "gc-comment"
export const ACTIVE_MARK = "gc-comment-active"

const SEARCH_PAUSE_MS = 250

export interface Mark { id: string; range: Range }

function registered(name: string): Highlight | null {
  if (typeof Highlight === "undefined" || !CSS.highlights) return null
  let highlight = CSS.highlights.get(name)
  if (!highlight) {
    highlight = new Highlight()
    CSS.highlights.set(name, highlight)
  }
  return highlight
}

function useRegistered(name: string, ranges: readonly Range[]) {
  useEffect(() => {
    const highlight = registered(name)
    ranges.forEach((range) => highlight?.add(range))
    return () => ranges.forEach((range) => highlight?.delete(range))
  }, [name, ranges])
}

const NO_MARKS: readonly Mark[] = []

/** The parts of a container whose text is kept apart, e.g. the pages of a PDF, of which only some are drawn. */
export interface PassageScopes {
  of: (node: Node) => HTMLElement | null
  /** The part `comment` lies in, null while its text is not there. */
  find: (root: HTMLElement, comment: PassageComment) => HTMLElement | null
}

function marksIn(root: HTMLElement, comments: readonly PassageComment[], scopes: PassageScopes | undefined): readonly Mark[] {
  if (comments.length === 0) return NO_MARKS
  const texts = new Map<HTMLElement, ReturnType<typeof shownText> & { hash: string }>()
  const readText = (scope: HTMLElement) => {
    const shown = shownText(scope)
    return { ...shown, hash: textHash(shown.text) }
  }
  return comments.flatMap((comment) => {
    const { id, anchor } = comment
    const scope = scopes ? scopes.find(root, comment) : root
    if (!scope) return []
    const shown = texts.get(scope) ?? readText(scope)
    texts.set(scope, shown)
    const at = locate(shown.text, anchor, shown.hash)
    const range = at === null ? null : rangeAt(shown, at, at + anchor.quote.length)
    return range ? [{ id, range }] : []
  })
}

/** The marks of `comments` in `root`; a comment without one is about text that changed. */
export function usePassageMarks(root: HTMLElement, comments: readonly PassageComment[], activeId: string | null, scopes?: PassageScopes): readonly Mark[] {
  const [marks, setMarks] = useState<readonly Mark[]>(NO_MARKS)
  const read = useEffectEvent(() => setMarks(marksIn(root, comments, scopes)))
  useEffect(() => {
    let frame = 0
    let pause: ReturnType<typeof setTimeout> | undefined
    let isWaiting = false
    const search = () => {
      frame = requestAnimationFrame(() => {
        isWaiting = false
        read()
        pause = setTimeout(() => {
          pause = undefined
          if (isWaiting) search()
        }, SEARCH_PAUSE_MS)
      })
    }
    const readSoon = () => {
      if (isWaiting) return
      isWaiting = true
      if (pause === undefined) search()
    }
    const stop = () => {
      cancelAnimationFrame(frame)
      clearTimeout(pause)
    }
    readSoon()
    if (comments.length === 0) return stop
    const observer = new MutationObserver(readSoon)
    observer.observe(root, { childList: true, characterData: true, subtree: true })
    return () => {
      observer.disconnect()
      stop()
    }
  }, [root, comments])
  const [ranges, setRanges] = useState<{ marks: readonly Mark[]; activeId: string | null; idle: Range[]; active: Range[] }>({ marks, activeId, idle: [], active: [] })
  if (ranges.marks !== marks || ranges.activeId !== activeId) {
    setRanges({
      marks,
      activeId,
      idle: marks.filter(({ id }) => id !== activeId).map(({ range }) => range),
      active: marks.filter(({ id }) => id === activeId).map(({ range }) => range),
    })
  }
  useRegistered(MARK, ranges.idle)
  useRegistered(ACTIVE_MARK, ranges.active)
  return marks
}

/** The mark under a point, the innermost (shortest) of several. */
export function markAt(marks: readonly Mark[], x: number, y: number): Mark | null {
  const hit = marks.filter(({ range }) => [...range.getClientRects()].some((rect) => x >= rect.left && x <= rect.right && y >= rect.top && y <= rect.bottom))
  return hit.sort((first, second) => first.range.toString().length - second.range.toString().length)[0] ?? null
}
