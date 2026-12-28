/**
 * The scrolling column of a conversation's turn cards, shared by the chat and Pi (windowing, follow-the-end, keyboard focus, resize).
 * - Works with `TopBarFit.roundedPageClip` (shared with the workbench's PDF pane) and `@gigachad/chat-ui`'s `turn.css`
 * - Trap: the clip is on only while the top bar's controls cover the column (`TopBarFit.card`); a clear bar lets cards scroll on behind it
 */
"use client"

import { Fragment, useCallback, useEffect, useEffectEvent, useLayoutEffect, useRef, useState, type ReactNode, type RefObject } from "react"
import { flushSync } from "react-dom"
import { useIsOwnKeyTarget } from "@/contexts/KeyScope"
import "@gigachad/chat-ui/turn.css"
import { useColumnWidth } from "@/components/ui/columnResize"
import { roundedPageClip, useTopBarFit } from "@/components/ui/top-bar/TopBarFit"
import { useTabActive } from "@/contexts/TabContext"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { useEventListener } from "@/hooks/useEventListener"
import { useResetOnChange } from "@/hooks/useResetOnChange"
import { registerFoldingColumn, REVEAL_EVENT } from "@/lib/findInPage"
import { listenForReaderScroll } from "@/lib/readerScroll"
import { isModKey, isTerminalKeyEvent } from "@/lib/utils"
import { ConversationTurnCard } from "./ConversationTurnCard"
import { TurnRail } from "./TurnRail"
import { WideModeToggle } from "./WideModeToggle"

/** Turns mounted at first and added per "Show earlier turns": older ones create no elements (smooth streaming). */
export const TURN_PAGE_SIZE = 20
/** Distance from the end (px) that still counts as reading the end, which the view then follows. */
const PINNED_SLACK_PX = 48
const GLIDE_MIN_MS = 350
const GLIDE_MAX_MS = 800
/** How long a turn is held in place after a glide, while the previews around it render. */
const GLIDE_HOLD_MS = 600
/** Load the earlier page while the button is still this far below the top edge, so an upward scroll continues into it. */
const LOAD_EARLIER_ROOT_MARGIN = "400px 0px 0px 0px"
/** Turns kept above the keyboard-focused one, so it sits a few rows below the top. */
const FOCUS_ROWS_ABOVE = 3
/** A turn card's side margin (`.gc-turn` in turn.css): the scroller's clip hugs the cards' edges. */
const TURN_CARD_MARGIN_PX = 12

/** One question and its answer as the column sees it. */
export interface ConversationTurn {
  /** Stable for the life of the turn: it does not change when an earlier turn goes. Open state is kept by it. */
  key: string
  /** The collapsed header's one line. */
  label: string
  /** Replaces the question's avatar in the collapsed header. */
  icon?: ReactNode
  /** Streaming or about to: always open, never collapsible. */
  live: boolean
}

/** A turn to mount, open and scroll to, once per `seq`. */
export interface ConversationReveal {
  key: string
  seq: number
  /** Scrolls to a place inside the opened turn, true when it found it; default: the turn's top. */
  scroll?: (root: HTMLElement) => boolean
}

export interface ConversationColumnProps<T extends ConversationTurn> {
  turns: readonly T[]
  /** A collapsed turn's preview under its header (e.g. a `TurnPreview`), null for none (no space is reserved for it then). */
  renderPreview: (turn: T, index: number) => ReactNode
  /** A collapsed turn's text for screen readers while its preview waits to render. */
  previewText?: (turn: T, index: number) => string | undefined
  /** All an open turn shows as text, in markdown: what the find bar searches while the turn is collapsed or not mounted. */
  searchText?: (turn: T, index: number) => string
  /** An open turn's card content (its regions); `collapse` is unset for a live turn. */
  renderBody: (turn: T, index: number, collapse: (() => void) | undefined) => ReactNode
  /** A row after a turn, e.g. a separator. */
  renderAfter?: (turn: T, index: number) => ReactNode
  /** A row before a turn, e.g. a fold standing in for hidden turns above it. */
  renderBefore?: (turn: T, index: number) => ReactNode
  /** Above the column, inside the scroller (e.g. a search bar). */
  header?: ReactNode
  /** Below the last turn, inside the column (e.g. held messages). */
  footer?: ReactNode
  reveal?: ConversationReveal | null
  /** Loads turns older than `turns`, which come in front of them; unset when there are none. */
  onLoadEarlier?: () => void
  /** Each new value scrolls to the end and follows it again, e.g. on send. */
  followSeq?: number
  /** Keeps the last turn clear of a floating composer. */
  paddingBottom?: number
  /** The turn column (`[data-chat-column]`), e.g. for passage comments on the answers in it. */
  onColumnChange?: (column: HTMLDivElement | null) => void
  /** The scroll container, for a caller that paints or listens in it. */
  scrollRef?: RefObject<HTMLDivElement | null>
  /** Wide mode held by the caller, e.g. across chats that remount the column; unset: the column holds its own. */
  wide?: boolean
  onWideChange?: (wide: boolean) => void
  /** A read-only view (e.g. a session preview): keys never reach it. */
  readOnly?: boolean
}

/** The mounted card of the turn `key`. */
function turnElement(root: HTMLElement, key: string): Element | undefined {
  return [...root.querySelectorAll("[data-turn-key]")].find((candidate) => candidate.getAttribute("data-turn-key") === key)
}

function isInView(root: HTMLElement, element: Element | undefined): boolean {
  if (!element) return false
  const view = root.getBoundingClientRect()
  const box = element.getBoundingClientRect()
  return box.bottom > view.top && box.top < view.bottom
}

/** Every mounted column's scroller, so a key is routed to one column only. */
const scrollers = new Set<RefObject<HTMLDivElement | null>>()
/** Keys a column took: a key from outside every column reaches the first column that takes it. */
const claimedKeys = new WeakSet<Event>()

/** The surface (scroller's parent, with its composer) of the innermost column holding `target`, null outside every column. */
function columnSurfaceOf(target: EventTarget | null): Element | null {
  if (!(target instanceof Node)) return null
  let found: Element | null = null
  for (const scroller of scrollers) {
    const surface = scroller.current?.parentElement
    if (surface?.contains(target) && (!found || found.contains(surface))) found = surface
  }
  return found
}

function isTextField(target: EventTarget | null): boolean {
  return target instanceof Element && target.closest("input, textarea, select, [contenteditable='true']") !== null
}

/** Scrolls the turn `key` to the top of the view, true when it is mounted. */
export function scrollToTurn(root: HTMLElement, key: string): boolean {
  const element = turnElement(root, key)
  element?.scrollIntoView({ block: "start", behavior: "instant" })
  return element !== undefined
}

const isAtEnd = (element: HTMLElement) => element.scrollHeight - element.scrollTop - element.clientHeight < PINNED_SLACK_PX

/** Scrolls to `top`, smoothly where the browser can. */
function glideTo(element: HTMLElement, top: number) {
  if (typeof element.scrollTo === "function") element.scrollTo({ top, behavior: "smooth" })
  else element.scrollTop = top
}

/**
 * Glides to a turn's start, instantly under reduced motion. Returns the cancel.
 * The turn's place is read again every frame: turns passed on the way render and change height, which a native smooth scroll would miss.
 * Those around it render just after the landing, so it is held there for a moment.
 */
function glideToTurn(root: HTMLElement, key: string, onDone: () => void): () => void {
  const distance = () => {
    const element = turnElement(root, key)
    if (!element) return 0
    const wanted = element.getBoundingClientRect().top - root.getBoundingClientRect().top
    return Math.max(-root.scrollTop, Math.min(wanted, root.scrollHeight - root.clientHeight - root.scrollTop))
  }
  const total = distance()
  const still = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches
  const duration = still ? 0 : Math.min(GLIDE_MAX_MS, GLIDE_MIN_MS + Math.abs(total) / 20)
  let began: number | null = null
  let frame = requestAnimationFrame(function step(now) {
    began ??= now
    const share = duration ? Math.min(1, (now - began) / duration) : 1
    const left = share < 0.5 ? 1 - 4 * share ** 3 : 4 * (1 - share) ** 3
    root.scrollTop += distance() - total * left
    if (now - began < duration + GLIDE_HOLD_MS) frame = requestAnimationFrame(step)
    else onDone()
  })
  return () => cancelAnimationFrame(frame)
}

/**
 * The column of a conversation's turns, shared by the chat and Pi: every turn a card, open or collapsed to its header over a preview.
 *
 * - The newest turn is open, a live one always, and stays open when a new one arrives while the reader is away from the end; others open and collapse on click, kept by `turn.key`
 * - Opens at the end and follows it while the reader is there, `paddingBottom` keeps the last turn clear of the floating composer.
 *   Until the reader first scrolls, clicks or types in it, late layout (diagrams, plots, the composer) keeps it at the end.
 *   Only a new turn glides into view, a streamed frame or an opened history jumps
 * - Mounts the newest `TURN_PAGE_SIZE` turns, earlier pages on scrolling up (or "Show earlier turns"); while the reader is away
 *   from the end the window's top stays put, so appended turns do not push the read ones out
 * - A collapsed turn renders its preview near the viewport only
 * - Ctrl/Cmd+Up/Down moves a keyboard focus over the turns, Enter opens or collapses the focused one, Escape drops the focus.
 *   A key from inside a column's surface (its composer too) reaches that column only, one from elsewhere in the active tab the
 *   first column that takes it, a text field outside every column keeps its keys. A `readOnly` column takes none
 * - `reveal` mounts and opens its turn, then scrolls to it (or where its `scroll` says) and holds the view there
 * - The find bar searches collapsed and unmounted turns by their `searchText` and opens one while it shows a hit there. A turn the
 *   reader clicks into meanwhile, or that is in view when the bar closes, stays open
 * - `TurnRail` beside it stands in for the hidden scrollbar
 * - Column width (drag a card edge, shared app-wide) and wide mode (the top bar's toggle)
 */
export function ConversationColumn<T extends ConversationTurn>({ turns, renderPreview, previewText, searchText, renderBody, renderAfter, renderBefore, header, footer, reveal = null, onLoadEarlier, followSeq = 0, paddingBottom, onColumnChange, scrollRef: outerScrollRef, wide: heldWide, onWideChange, readOnly = false }: ConversationColumnProps<T>) {
  const [toggled, setToggled] = useState<Record<string, boolean>>({})
  const [pageCount, setPageCount] = useState(TURN_PAGE_SIZE)
  /** First mounted turn while the reader is away from the end, null while following the end. */
  const [anchor, setAnchor] = useState<number | null>(null)
  /** The reader asked for turns not loaded yet, and none came. */
  const [isLoadAsked, setIsLoadAsked] = useState(false)
  const [focusedKey, setFocusedKey] = useState<string | null>(null)
  const [ownWide, setOwnWide] = useState(false)
  const wide = heldWide ?? ownWide
  const toggleWide = () => {
    if (heldWide === undefined) setOwnWide(!ownWide)
    onWideChange?.(!wide)
  }
  const { width: columnWidth, startResize } = useColumnWidth()
  const scrollRef = useRef<HTMLDivElement>(null)
  /** The scroller into `scrollRef` and the caller's. */
  const attachScroller = useCallback((element: HTMLDivElement | null) => {
    scrollRef.current = element
    if (outerScrollRef) outerScrollRef.current = element
  }, [outerScrollRef])
  const columnRef = useRef<HTMLDivElement>(null)
  const attachColumn = useCallback((element: HTMLDivElement | null) => {
    columnRef.current = element
    onColumnChange?.(element)
  }, [onColumnChange])
  const earlierRef = useRef<HTMLButtonElement>(null)
  const pinnedRef = useRef(true)
  /** Late layout keeps the view at the end until the reader first interacts or a jump moves it. */
  const settlingRef = useRef(true)
  /** A new turn is gliding into view: the scroll events on its way do not count as the reader leaving the end. */
  const glidingRef = useRef(false)
  /** Cancels the running glide to a turn, null when there is none. */
  const cancelJumpRef = useRef<(() => void) | null>(null)
  const endJump = () => {
    cancelJumpRef.current?.()
    cancelJumpRef.current = null
  }
  const turnCountRef = useRef(turns.length)
  const lastKeyRef = useRef(turns.at(-1)?.key)
  /** Distance from the content's end to the viewport top before a page is prepended, restored after. */
  const restoreRef = useRef<number | null>(null)

  const endAnchored = Math.max(0, turns.length - pageCount)
  const start = Math.min(anchor ?? endAnchored, Math.max(0, turns.length - 1))
  const isOpen = (turn: T, index: number) => turn.live || (toggled[turn.key] ?? index === turns.length - 1)

  // A new turn collapses the one before it only for a reader at the end: one reading further up keeps every card as it is
  const lastKey = turns.at(-1)?.key
  const [newestKey, setNewestKey] = useState(lastKey)
  if (newestKey !== lastKey) {
    setNewestKey(lastKey)
    if (anchor !== null && newestKey !== undefined) setToggled((current) => (newestKey in current ? current : { ...current, [newestKey]: true }))
  }

  // Following again resets the window to the end; the ref is set before the scroll below reads it
  useResetOnChange(followSeq, () => setAnchor(null))
  useLayoutEffect(() => {
    if (!followSeq) return
    endJump()
    pinnedRef.current = true
  }, [followSeq])

  useLayoutEffect(() => {
    const element = scrollRef.current
    const previous = turnCountRef.current
    turnCountRef.current = turns.length
    // Only a new last turn glides in: turns shown again above it (an opened fold) keep the end where it is
    const appended = lastKeyRef.current !== turns.at(-1)?.key
    lastKeyRef.current = turns.at(-1)?.key
    if (!element) return
    if (restoreRef.current !== null) {
      element.scrollTop = element.scrollHeight - restoreRef.current
      restoreRef.current = null
    } else if (pinnedRef.current) {
      if (previous > 0 && turns.length > previous && appended) {
        glidingRef.current = true
        glideTo(element, element.scrollHeight)
      } else {
        element.scrollTop = element.scrollHeight
      }
    }
  })

  // The reader's first touch ends settling and any glide
  const interact = () => {
    settlingRef.current = false
    glidingRef.current = false
    endJump()
  }
  useEventListener(scrollRef, "wheel", interact, { passive: true })
  useEventListener(scrollRef, "touchstart", interact, { passive: true })
  useEventListener(scrollRef, "pointerdown", interact)
  useEventListener(scrollRef, "keydown", interact)
  // The find bar shows a hit: held there like a reveal of its own
  useEventListener(scrollRef, REVEAL_EVENT, () => {
    interact()
    pinnedRef.current = false
  })

  // The clip-path above also clips hit-testing: a wheel beside the cards lands on the parent, so it is passed on
  useEffect(() => {
    const scroller = scrollRef.current
    const parent = scroller?.parentElement
    if (!scroller || !parent) return
    const forward = (event: WheelEvent) => {
      // The rail's ticks scroll the column, its card scrolls itself
      const onRail = event.target instanceof Element && event.target.closest("[data-turn-rail]") !== null && !event.target.closest("[data-turn-rail-card]")
      if ((event.target !== parent && !onRail) || event.ctrlKey) return
      interact()
      scroller.scrollBy({ top: event.deltaY, left: event.deltaX })
    }
    parent.addEventListener("wheel", forward, { passive: true })
    const stopListening = listenForReaderScroll(scroller, interact)
    return () => {
      parent.removeEventListener("wheel", forward)
      stopListening()
    }
  }, [])

  useEffect(() => {
    const element = scrollRef.current
    const column = columnRef.current
    if (!element || !column || typeof ResizeObserver === "undefined") return
    // Not gated on `pinnedRef`: scroll anchoring shifts the view when content above grows, which is no reader scroll
    const keepAtEnd = new ResizeObserver(() => {
      if (!settlingRef.current) return
      element.scrollTop = element.scrollHeight
      pinnedRef.current = true
    })
    keepAtEnd.observe(element)
    keepAtEnd.observe(column)
    return () => keepAtEnd.disconnect()
  }, [])

  // Turns loaded in front move the anchor with them, so the mounted turns stay the same. The effect then mounts a page of them,
  // but only for a reader who asked: those a search or the background loaded mount nothing
  const firstKey = turns[0]?.key
  const [knownFirst, setKnownFirst] = useState({ firstKey, count: turns.length })
  const isFirstTurnNew = knownFirst.firstKey !== firstKey
  const [loadedSeq, setLoadedSeq] = useState(0)
  if (isFirstTurnNew || knownFirst.count !== turns.length) setKnownFirst({ firstKey, count: turns.length })
  if (isFirstTurnNew) {
    const formerFirst = turns.findIndex((turn) => turn.key === knownFirst.firstKey)
    // Items before the first prompt join the last loaded turn, and their own turn is gone
    const added = formerFirst >= 0 ? formerFirst : Math.max(0, turns.length - knownFirst.count)
    if (anchor !== null) setAnchor(anchor + added)
    if (isLoadAsked) {
      setIsLoadAsked(false)
      setLoadedSeq(loadedSeq + 1)
    }
  }

  const showEarlier = useCallback(() => {
    if (start === 0) {
      if (!onLoadEarlier) return
      setIsLoadAsked(true)
      onLoadEarlier()
      return
    }
    const element = scrollRef.current
    if (element) restoreRef.current = element.scrollHeight - element.scrollTop
    if (anchor === null) setPageCount((count) => count + TURN_PAGE_SIZE)
    else setAnchor(Math.max(0, anchor - TURN_PAGE_SIZE))
  }, [anchor, start, onLoadEarlier])

  // Ahead of need: read before the reader reaches the top
  const isAway = anchor !== null
  useEffect(() => { if (isAway) onLoadEarlier?.() }, [isAway, onLoadEarlier])

  const shownLoadRef = useRef(0)
  useEffect(() => {
    if (shownLoadRef.current === loadedSeq || start === 0) return
    // After the paint: the page is mounted against the height with the anchor moved
    const frame = requestAnimationFrame(() => {
      shownLoadRef.current = loadedSeq
      showEarlier()
    })
    return () => cancelAnimationFrame(frame)
  }, [loadedSeq, start, showEarlier])

  useEffect(() => {
    const button = earlierRef.current
    const root = scrollRef.current
    if (!button || !root || typeof IntersectionObserver === "undefined") return
    const observer = new IntersectionObserver((entries) => {
      // Only on a real upward scroll: at scrollTop 0 on open it would race the first scroll to the end
      if (entries[0]?.isIntersecting && root.scrollTop > 0) showEarlier()
    }, { root, rootMargin: LOAD_EARLIER_ROOT_MARGIN, threshold: 0 })
    observer.observe(button)
    return () => observer.disconnect()
  }, [showEarlier, start])

  const onScroll = () => {
    const element = scrollRef.current
    if (!element) return
    const pinned = isAtEnd(element)
    // A glide that starts at the end would count as following it, and unmount its own target
    if (cancelJumpRef.current) return
    if (glidingRef.current) {
      if (!pinned) return
      glidingRef.current = false
    }
    pinnedRef.current = pinned
    if (pinned && anchor !== null) setAnchor(null)
    if (!pinned && anchor === null) setAnchor(start)
  }

  // A reveal mounts and opens its turn while rendering, once its turn is there, then the effect scrolls to it, once per `seq`
  const [revealedSeq, setRevealedSeq] = useState<number | null>(null)
  // Not in the pass that moves the anchor: `start` is still the former one
  if (reveal && reveal.seq !== revealedSeq && !isFirstTurnNew) {
    const index = turns.findIndex((turn) => turn.key === reveal.key)
    if (index >= 0) {
      setRevealedSeq(reveal.seq)
      if (index < start) setAnchor(index)
      setToggled((current) => (current[reveal.key] ? current : { ...current, [reveal.key]: true }))
    }
  }
  const scrolledSeq = useRef<number | null>(null)
  useEffect(() => {
    const root = scrollRef.current
    if (!reveal || !root || revealedSeq !== reveal.seq || scrolledSeq.current === reveal.seq) return
    scrolledSeq.current = reveal.seq
    interact()
    // Held where it lands: a scroll to the end would undo the jump
    if (reveal.scroll ? reveal.scroll(root) : scrollToTurn(root, reveal.key)) pinnedRef.current = false
  }, [reveal, revealedSeq])

  /** The turn the find bar opened, and what `toggled` said of it before. */
  const unfoldedRef = useRef<{ key: string; before: boolean | undefined } | null>(null)
  /** The turn the find bar opened last. */
  const [instantKey, setInstantKey] = useState<string | null>(null)
  const foldedTurns = useEffectEvent(() => turns.flatMap((turn, index) => {
    const isMounted = index >= start
    return isMounted && isOpen(turn, index) ? [] : [{ key: turn.key, text: searchText?.(turn, index) ?? turn.label, isMounted }]
  }))
  const unfold = useEffectEvent((key: string | null) => {
    const former = unfoldedRef.current
    const index = turns.findIndex((turn) => turn.key === key)
    if (former ? former.key === key && index >= start && isOpen(turns[index], index) : index < 0) return
    unfoldedRef.current = index < 0 || isOpen(turns[index], index) ? null : { key: turns[index].key, before: toggled[turns[index].key] }
    if (index >= 0) {
      interact()
      pinnedRef.current = false
    }
    const root = scrollRef.current
    // Only a reader who is at the former turn goes with it as it collapses
    const isAtFormer = !!root && !!former && isInView(root, turnElement(root, former.key))
    flushSync(() => {
      if (index >= 0 && index < start) setAnchor(index)
      if (index >= 0) setInstantKey(turns[index].key)
      setToggled((current) => {
        const next = { ...current }
        if (former && former.before === undefined) delete next[former.key]
        else if (former) next[former.key] = former.before ?? false
        if (index >= 0) next[turns[index].key] = true
        return next
      })
    })
    // After the collapse, which is instant too: from here on the reader's own toggles ease again
    if (!unfoldedRef.current) setInstantKey(null)
    if (!root) return
    if (index >= 0) scrollToTurn(root, turns[index].key)
    else if (former && isAtFormer) turnElement(root, former.key)?.scrollIntoView?.({ block: "nearest", behavior: "instant" })
  })
  const release = useEffectEvent(() => {
    const root = scrollRef.current
    const unfolded = unfoldedRef.current
    if (!root || !unfolded) return
    // A hidden tab has no layout to tell where its reader is, nor to correct a collapse by
    if (root.clientHeight === 0 || isInView(root, turnElement(root, unfolded.key))) {
      // The reader is at it: from here on it is theirs
      unfoldedRef.current = null
      setInstantKey(null)
      return
    }
    const inView = [...root.querySelectorAll("[data-turn-key]")].find((turn) => isInView(root, turn))
    const before = inView?.getBoundingClientRect().top ?? 0
    unfold(null)
    // WebKitGTK has no scroll anchoring
    const shift = (inView?.getBoundingClientRect().top ?? 0) - before
    if (shift !== 0) root.scrollTop += shift
  })
  useEffect(() => {
    const column = columnRef.current
    return column ? registerFoldingColumn(column, { foldedTurns: () => foldedTurns(), unfold: (key) => unfold(key), release: () => release() }) : undefined
  }, [])
  useEventListener(scrollRef, "pointerdown", (event) => {
    const root = scrollRef.current
    const unfolded = unfoldedRef.current
    if (root && unfolded && event.target instanceof Node && turnElement(root, unfolded.key)?.contains(event.target)) {
      unfoldedRef.current = null
      setInstantKey(null)
    }
  })

  // A rail jump mounts and opens its turn first, then the effect glides to it
  const [jump, setJump] = useState<{ key: string } | null>(null)
  const jumpToTurn = (key: string) => {
    const index = turns.findIndex((turn) => turn.key === key)
    if (index < start) setAnchor(index)
    interact()
    pinnedRef.current = false
    setToggled((current) => ({ ...current, [key]: true }))
    setJump({ key })
  }
  useEffect(() => {
    const root = scrollRef.current
    if (!jump || !root) return
    cancelJumpRef.current = glideToTurn(root, jump.key, () => {
      cancelJumpRef.current = null
      pinnedRef.current = isAtEnd(root)
    })
    return endJump
  }, [jump])

  // Keyboard focus, by key so it stays on its turn when an earlier one goes
  const focusIndex = focusedKey === null ? -1 : turns.findIndex((turn) => turn.key === focusedKey)
  const moveFocus = (step: 1 | -1) => {
    if (turns.length === 0) return
    const from = focusIndex >= 0 ? focusIndex : step > 0 ? -1 : turns.length
    const next = Math.max(0, Math.min(from + step, turns.length - 1))
    // The turns above it are mounted, so it can sit below them
    const above = Math.max(0, next - FOCUS_ROWS_ABOVE)
    if (above < start) setAnchor(above)
    interact()
    pinnedRef.current = false
    setFocusedKey(turns[next].key)
  }
  const toggleFocused = () => {
    const turn = turns[focusIndex]
    if (turn && !turn.live) setToggled((current) => ({ ...current, [turn.key]: !isOpen(turn, focusIndex) }))
    setFocusedKey(null)
  }
  const tabActive = useTabActive()
  useEffect(() => {
    scrollers.add(scrollRef)
    return () => { scrollers.delete(scrollRef) }
  }, [])
  const isOwnKeyTarget = useIsOwnKeyTarget()
  // Capture phase so these shortcuts win over editor and input handlers
  useEventListener("window", "keydown", (event) => {
    if (isTerminalKeyEvent(event) || claimedKeys.has(event) || !isOwnKeyTarget(event.target)) return
    const own = scrollRef.current?.parentElement
    const surface = columnSurfaceOf(event.target)
    if (!own || (surface ? surface !== own : isTextField(event.target))) return
    const move = isModKey(event) && (event.key === "ArrowUp" || event.key === "ArrowDown")
    // Enter only from this surface or the page, never from a control elsewhere, nor from a question being edited
    const confirm = event.key === "Enter" && focusIndex >= 0 && (surface === own || event.target === document.body) && !(isTextField(event.target) && scrollRef.current?.contains(event.target as Node))
    if (!move && !confirm) return
    claimedKeys.add(event)
    event.preventDefault()
    event.stopPropagation()
    if (confirm) return toggleFocused()
    moveFocus(event.key === "ArrowDown" ? 1 : -1)
    scrollRef.current?.focus({ preventScroll: true })
  }, { capture: true, active: tabActive && !readOnly })
  useEscapeLayer(() => setFocusedKey(null), focusIndex >= 0)

  // The focused turn sits FOCUS_ROWS_ABOVE turns below the top, or the first turn at the top
  const scrollToFocus = useEffectEvent(() => {
    const root = scrollRef.current
    if (!root || focusIndex < 0) return
    const atTop = focusIndex < FOCUS_ROWS_ABOVE
    const above = turns[atTop ? 0 : focusIndex - FOCUS_ROWS_ABOVE]
    const element = above && turnElement(root, above.key)
    if (!element) return
    const rect = element.getBoundingClientRect()
    glideTo(root, root.scrollTop + (atTop ? rect.top : rect.bottom) - root.getBoundingClientRect().top)
  })
  useEffect(() => {
    if (focusedKey !== null) scrollToFocus()
  }, [focusedKey])

  /** One expand and one collapse per key, so a memoized turn keeps its props. */
  const [handlers] = useState(() => new Map<string, { expand: () => void; collapse: () => void }>())
  const handlersOf = (key: string) => {
    let entry = handlers.get(key)
    if (!entry) {
      entry = {
        expand: () => {
          setToggled((current) => ({ ...current, [key]: true }))
          setFocusedKey(null)
        },
        collapse: () => setToggled((current) => ({ ...current, [key]: false })),
      }
      handlers.set(key, entry)
    }
    return entry
  }

  // Only while the bar's controls cover the column (a card bar, see `TopBarFit`): the surface then starts below the bar, and cards
  // scrolled past its top vanish like the workbench's PDF pane, behind an edge rounded like the cards' corners at their own width.
  // A clear bar leaves the transcript scrolling on behind it to the window's top edge.
  const isBarOverColumn = useTopBarFit()?.card ?? false
  const shownColumnWidth = wide ? "100%" : `min(100%, ${columnWidth}px)`
  const cardsClip = roundedPageClip(`calc(${shownColumnWidth} - ${2 * TURN_CARD_MARGIN_PX}px)`, { roundBottom: false, radius: "var(--gc-turn-radius)" })

  return (
    <>
    <div
      ref={attachScroller}
      onScroll={onScroll}
      tabIndex={-1}
      // No scrollbar, like the PDF pane: it would sit outside the clip, and its gutter would shift the cards off the clip's center.
      // Hidden in both states, so the cards keep the place the bar's fit was measured at when the clip turns on
      className="min-h-0 flex-1 overflow-y-auto text-ink outline-none [scrollbar-width:none]"
      style={{ paddingBottom, clipPath: isBarOverColumn ? cardsClip : undefined }}
    >
      {header}
      <div ref={attachColumn} data-chat-column className="mx-auto" style={{ maxWidth: wide ? undefined : columnWidth }}>
        {(start > 0 || onLoadEarlier) && (
          <button ref={earlierRef} type="button" onClick={showEarlier} className="mx-auto mt-3 block rounded px-2 py-1 text-xs text-ink-muted hover:text-ink">
            Show earlier turns
          </button>
        )}
        {turns.slice(start).map((turn, offset) => {
          const index = start + offset
          const open = isOpen(turn, index)
          const { expand, collapse } = handlersOf(turn.key)
          const after = renderAfter?.(turn, index)
          const before = renderBefore?.(turn, index)
          return (
            <Fragment key={turn.key}>
              {before}
              <ConversationTurnCard
                turnKey={turn.key}
                label={turn.label}
                icon={turn.icon}
                open={open}
                atEnd={turn.live || index === turns.length - 1}
                live={turn.live}
                focused={turn.key === focusedKey}
                instant={turn.key === instantKey}
                content={open ? renderBody(turn, index, turn.live ? undefined : collapse) : renderPreview(turn, index)}
                pendingText={open ? undefined : previewText?.(turn, index)}
                onExpand={expand}
                onResizeStart={wide ? undefined : startResize}
              />
              {after}
            </Fragment>
          )
        })}
        {footer}
      </div>
      <WideModeToggle wide={wide} onToggle={toggleWide} />
    </div>
    <TurnRail turns={turns} scroller={scrollRef} bottom={paddingBottom} columnWidth={columnWidth} renderBody={renderBody} onJump={jumpToTurn} onEnter={onLoadEarlier} />
    </>
  )
}
