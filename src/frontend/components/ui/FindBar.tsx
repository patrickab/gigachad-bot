// The app's find bar on Ctrl+F (Cmd+F), in place of the browser's: which the desktop app does not have.
// - Terminals keep the key. A notebook does not: JupyterLab's search, which its library binds, finds nothing outside of it
// - Hits are painted with the CSS Custom Highlight API (`find-in-page` in globals.css), the page's DOM stays untouched
// - A hit in a collapsed turn of a conversation opens it while the hit is shown; stepping on collapses it again.
//   Closing the bar never moves the view: a turn in view stays open, one out of it collapses
// - The page goes on changing below an open bar (streaming, tab switches): hits are searched again, the shown one is kept
"use client"

import { useEffect, useEffectEvent, useRef, useState } from "react"
import { ChevronDown, ChevronUp, Search, X } from "lucide-react"
import { IconButton } from "@/components/ui/IconButton"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { useEventListener } from "@/hooks/useEventListener"
import { findInPage, firstHitInView, isFolded, isShown, MAX_HITS, revealHit, turnKeyOf, type FoldedHit, type FoldingColumn, type Hit } from "@/lib/findInPage"
import { isTerminalKeyEvent } from "@/lib/utils"

const HIGHLIGHT = "find-in-page"
const CURRENT_HIGHLIGHT = "find-in-page-current"
/** A changing page is searched again at most this often. */
const REFRESH_DELAY_MS = 250
/** A collapsed turn opens for a typed query once the typing rests. */
const UNFOLD_DELAY_MS = 300
/** The page around a turn just opened settles for this long, e.g. the turns above it load: its hit is held in view. */
const HOLD_MS = 500
/** Room between the bar and a hit it scrolled to. */
const BAR_CLEARANCE_PX = 8
/** A longer selection is a passage, not something to look for. */
const MAX_SEED_LENGTH = 100

const isRange = (hit: Hit): hit is Range => !isFolded(hit)

function paint(hits: readonly Hit[], index: number): void {
  if (typeof Highlight === "undefined" || !CSS.highlights) return
  CSS.highlights.set(HIGHLIGHT, new Highlight(...hits.filter(isRange)))
  const current = new Highlight(...hits.slice(index, index + 1).filter(isRange))
  current.priority = 1
  CSS.highlights.set(CURRENT_HIGHLIGHT, current)
}

function clearPaint(): void {
  if (typeof CSS === "undefined" || !CSS.highlights) return
  CSS.highlights.delete(HIGHLIGHT)
  CSS.highlights.delete(CURRENT_HIGHLIGHT)
}

/** The selected words, "" when nothing or more than a line is selected. */
function selectedWords(): string {
  const text = window.getSelection()?.toString().trim() ?? ""
  return text.length <= MAX_SEED_LENGTH && !text.includes("\n") ? text : ""
}

/** Mount once per page. Enter and Shift+Enter step through the hits, Escape closes. */
export function FindBar() {
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState("")
  const [position, setPosition] = useState({ index: 0, count: 0 })
  const barRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLInputElement>(null)
  const hitsRef = useRef<Hit[]>([])
  /** Where the shown hit starts, as plain values: a text node written anew throws its ranges back to its start. */
  const shownRef = useRef<{ node: Node; offset: number } | null>(null)
  /** The turn opened for the shown hit. */
  const unfoldedRef = useRef<{ column: FoldingColumn; key: string } | null>(null)
  /** The hit whose turn opened without its text, which is still loading. */
  const awaitedRef = useRef<FoldedHit | null>(null)
  const unfoldTimerRef = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  /** The next frame of a hold. */
  const holdFrameRef = useRef(0)
  const returnFocusRef = useRef<HTMLElement | null>(null)

  const show = (hits: Hit[], index: number) => {
    hitsRef.current = hits
    const hit = hits[index]
    shownRef.current = hit && !isFolded(hit) ? { node: hit.startContainer, offset: hit.startOffset } : null
    paint(hits, index)
    setPosition((shown) => shown.index === index && shown.count === hits.length ? shown : { index, count: hits.length })
  }

  /** The place of the shown hit among `hits`, -1 once it is gone. */
  const shownAmong = (hits: readonly Hit[]) => {
    const shown = shownRef.current
    return shown ? hits.findIndex((hit) => !isFolded(hit) && hit.startContainer === shown.node && hit.startOffset === shown.offset) : -1
  }

  /** The place of a hit of a former search whose turn is open by now, -1 while the turn shows none. */
  const openedAmong = (hits: readonly Hit[], { key, ordinal }: FoldedHit) => {
    const first = hits.findIndex((hit) => !isFolded(hit) && turnKeyOf(hit) === key)
    if (first < 0) return -1
    let last = first
    while (last < first + ordinal && hits[last + 1] && !isFolded(hits[last + 1]) && turnKeyOf(hits[last + 1]) === key) last++
    return last
  }

  /**
   * `hits` with the hit of a turn that opened without its text kept at its place, so a step goes on from there.
   * Unchanged when the turn was collapsed again, null when it is no longer on the page.
   */
  const withAwaited = (hits: Hit[], awaited: FoldedHit): { hits: Hit[]; index: number } | null => {
    const folded = hits.findIndex((hit) => isFolded(hit) && hit.column === awaited.column && hit.key === awaited.key)
    if (folded >= 0) return { hits, index: folded }
    const card = `[data-turn-key="${CSS.escape(awaited.key)}"]`
    const turn = awaited.element.matches(card) ? awaited.element : awaited.element.querySelector(card)
    if (!turn?.isConnected || !isShown(turn)) return null
    const isAfter = (hit: Hit) => (turn.compareDocumentPosition(isFolded(hit) ? hit.element : hit.startContainer) & Node.DOCUMENT_POSITION_FOLLOWING) !== 0
    const next = hits.findIndex(isAfter)
    const index = next < 0 ? hits.length : next
    return { hits: hits.toSpliced(index, 0, awaited), index }
  }

  /** Scrolls to the shown hit, clear of the bar. */
  const revealShown = () => {
    const shown = hitsRef.current[shownAmong(hitsRef.current)]
    if (shown && !isFolded(shown)) revealHit(shown, (barRef.current?.getBoundingClientRect().bottom ?? 0) + BAR_CLEARANCE_PX)
  }
  const revealOnOpen = useEffectEvent(revealShown)

  const endHold = () => cancelAnimationFrame(holdFrameRef.current)
  const holdShown = () => {
    endHold()
    const end = performance.now() + HOLD_MS
    const hold = () => {
      revealShown()
      if (performance.now() < end) holdFrameRef.current = requestAnimationFrame(hold)
    }
    holdFrameRef.current = requestAnimationFrame(hold)
  }

  /** Moves the page to a hit: opens its turn and collapses the one opened before. */
  const goTo = (hits: Hit[], index: number, text: string) => {
    clearTimeout(unfoldTimerRef.current)
    unfoldTimerRef.current = undefined
    awaitedRef.current = null
    endHold()
    show(hits, index)
    const hit = hits[index]
    const unfolded = unfoldedRef.current
    if (hit && isFolded(hit)) {
      if (unfolded && unfolded.column !== hit.column) unfolded.column.unfold(null)
      hit.column.unfold(hit.key)
      unfoldedRef.current = hit
      const found = findInPage(text)
      const opened = openedAmong(found, hit)
      const waiting = opened < 0 ? withAwaited(found, hit) : null
      if (waiting) awaitedRef.current = hit
      show(waiting?.hits ?? found, waiting?.index ?? Math.max(0, opened))
    } else if (unfolded && !(hit && turnKeyOf(hit) === unfolded.key)) {
      unfolded.column.unfold(null)
      unfoldedRef.current = null
      const found = findInPage(text)
      show(found, Math.max(0, shownAmong(found)))
    }
    revealShown()
    if (hit && isFolded(hit)) holdShown()
  }

  const search = (text: string) => {
    setQuery(text)
    awaitedRef.current = null
    const hits = findInPage(text)
    const kept = shownAmong(hits)
    const index = kept >= 0 ? kept : firstHitInView(hits)
    if (!hits[index] || !isFolded(hits[index])) return goTo(hits, index, text)
    clearTimeout(unfoldTimerRef.current)
    show(hits, index)
    unfoldTimerRef.current = setTimeout(() => goTo(hits, index, text), UNFOLD_DELAY_MS)
  }

  /** Search the changed page again without moving it; returns the place of the shown hit. */
  const searchAgain = () => {
    const hits = findInPage(query)
    if (awaitedRef.current) {
      const arrived = openedAmong(hits, awaitedRef.current)
      if (arrived >= 0) {
        goTo(hits, arrived, query)
        return arrived
      }
      const waiting = withAwaited(hits, awaitedRef.current)
      if (waiting) {
        show(waiting.hits, waiting.index)
        return waiting.index
      }
      awaitedRef.current = null
    }
    const kept = shownAmong(hits)
    // Capped hits are those around the view, so an index into the former ones says nothing
    const nearest = hits.length === MAX_HITS ? firstHitInView(hits) : Math.max(0, Math.min(position.index, hits.length - 1))
    const index = kept >= 0 ? kept : nearest
    show(hits, index)
    return index
  }
  const refresh = useEffectEvent(searchAgain)

  const step = (delta: 1 | -1) => {
    // A step may come before the refresh that follows a change
    const isStale = hitsRef.current.some((hit) => !isFolded(hit) && hit.collapsed)
    const from = isStale ? searchAgain() : position.index
    const hits = hitsRef.current
    if (hits.length === 0) return
    // A hit whose turn was still to open comes first
    const isDue = unfoldTimerRef.current !== undefined
    goTo(hits, isDue ? from : (from + delta + hits.length) % hits.length, query)
  }

  const close = () => {
    setOpen(false)
    endHold()
    clearTimeout(unfoldTimerRef.current)
    unfoldTimerRef.current = undefined
    awaitedRef.current = null
    unfoldedRef.current?.column.release()
    unfoldedRef.current = null
    hitsRef.current = []
    shownRef.current = null
    // Whoever went on working elsewhere keeps the focus there
    const focused = document.activeElement
    if (!focused || focused === document.body || barRef.current?.contains(focused)) returnFocusRef.current?.focus({ preventScroll: true })
    returnFocusRef.current = null
  }

  useEscapeLayer(close, open)

  // Whoever moves the page or goes on typing is not held; first, as the listeners below stop the event
  useEventListener("window", "keydown", endHold, { capture: true })
  useEventListener("window", "wheel", endHold, { capture: true, passive: true })
  useEventListener("window", "touchstart", endHold, { capture: true, passive: true })
  useEventListener("window", "pointerdown", endHold, { capture: true })
  useEffect(() => () => cancelAnimationFrame(holdFrameRef.current), [])

  // Both listen from the page's mount on in the capture phase: ahead of notebooks, which take Ctrl+F there, and of the dialogs
  // that take Enter there, whatever has the focus
  useEventListener("window", "keydown", (event) => {
    const isFindKey = (event.ctrlKey || event.metaKey) && !event.altKey && !event.shiftKey && event.key.toLowerCase() === "f"
    if (!isFindKey || isTerminalKeyEvent(event)) return
    event.preventDefault()
    event.stopImmediatePropagation()
    if (!open) {
      returnFocusRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null
      setOpen(true)
    }
    const isInBar = barRef.current?.contains(document.activeElement) ?? false
    search((!isInBar && selectedWords()) || query)
    inputRef.current?.focus()
    inputRef.current?.select()
  }, { capture: true })

  useEventListener("window", "keydown", (event) => {
    if (event.key !== "Enter" || !(event.target instanceof Node) || !barRef.current?.contains(event.target)) return
    event.stopImmediatePropagation()
    // On a button Enter presses it
    if (event.target !== inputRef.current || event.isComposing) return
    event.preventDefault()
    step(event.shiftKey ? -1 : 1)
  }, { capture: true })

  useEffect(() => {
    if (!open) return
    // The top layer: no window, menu or dialog covers the bar
    barRef.current?.showPopover?.()
    // The first search came before the bar, which may cover its hit
    revealOnOpen()
    inputRef.current?.focus()
    inputRef.current?.select()
    let timer: ReturnType<typeof setTimeout> | undefined
    const observer = new MutationObserver((records) => {
      if (records.every(({ target }) => barRef.current?.contains(target))) return
      timer ??= setTimeout(() => { timer = undefined; refresh() }, REFRESH_DELAY_MS)
    })
    observer.observe(document.body, { subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ["class", "hidden", "inert"] })
    return () => {
      observer.disconnect()
      clearTimeout(timer)
      clearPaint()
    }
  }, [open])

  if (!open) return null

  const { index, count } = position
  const hasQuery = query.trim() !== ""
  return (
    // Centred below the shown tab's `TopBar` (`--top-bar`), so it follows the sidebars; in the window where there is none
    <div
      ref={barRef}
      popover="manual"
      role="search"
      aria-label="Find in page"
      data-find-bar
      className="fixed inset-auto left-1/2 top-15 z-[200] m-0 flex -translate-x-1/2 supports-[anchor-name:--top-bar]:left-[anchor(--top-bar_center,50%)] h-10 w-88 max-w-[calc(100vw-2rem)] items-center overflow-hidden rounded-xl border-0 bg-surface-elevated pl-3 pr-1.5 text-ink shadow-[var(--shadow-xl),var(--inner-highlight)]"
    >
      <Search className="h-3.5 w-3.5 shrink-0 text-ink-faint" aria-hidden="true" />
      <input
        ref={inputRef}
        type="text"
        aria-label="Find in page"
        value={query}
        onChange={(event) => search(event.target.value)}
        autoComplete="off"
        className="h-full min-w-0 flex-1 bg-transparent px-2.5 text-sm text-ink outline-none"
      />
      <span role="status" className={`shrink-0 px-2 text-xs tabular-nums ${hasQuery && count === 0 ? "text-danger" : "text-ink-muted"}`}>
        {hasQuery && `${count === 0 ? 0 : index + 1} / ${count}${count === MAX_HITS ? "+" : ""}`}
      </span>
      <IconButton icon={ChevronUp} label="Previous hit" disabled={count === 0} onClick={() => step(-1)} />
      <IconButton icon={ChevronDown} label="Next hit" disabled={count === 0} onClick={() => step(1)} />
      <IconButton icon={X} label="Close" onClick={close} />
    </div>
  )
}
