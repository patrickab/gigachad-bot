// The phone's scrolling transcript of one agent thread, smooth on thousands of items without a virtualization library.
// - At the bottom renders only the newest `PAGE_SIZE` items; nearing the top of them adds a page and keeps the reader's place.
//   "Show earlier" does the same by hand, e.g. when grouped steps leave nothing to scroll
// - Rows skip layout and paint off screen (`content-visibility: auto`) and are memoized per item, so a streamed delta
//   re-renders the streaming row only
// - Consecutive tool calls and thoughts are one row (`StepGroup`): the phone shows what was said, the steps open on tap
// - Follows the bottom while the reader is there; scrolled up, the first shown item is held, so new items neither remove
//   what is being read nor move it. Back at the bottom only the newest page is shown again
// - The thread opens with its newest items; the rest arrives in the background, at once when the reader scrolls up, and changes nothing they see
// - Reads the transcript through `useThreadSelector`: it is the only part of the conversation that re-renders per delta
"use client"

import { useCallback, useEffect, useEffectEvent, useLayoutEffect, useMemo, useRef, useState } from "react"
import { ArrowDown } from "lucide-react"
import { VisualOutputs } from "@/components/content/VisualActions"
import { StatusDot } from "@/components/ui/StatusDot"
import { useThreadSelector, useWholeTranscript } from "@/features/threads/useThread"
import { liveThread, type LiveThreadState, type ThreadItem } from "@/lib/client"
import { StepGroup, TranscriptItemView, TranscriptThreadContext } from "./transcriptParts"
import { transcriptRows } from "./transcriptRows"

const PAGE_SIZE = 200
/** Show the earlier page while the reader is still this far below the top, so scrolling up continues into it. */
const SHOW_EARLIER_ROOT_MARGIN = "800px 0px 0px 0px"
/** How close to the bottom (px) still counts as reading the newest item. */
const BOTTOM_SLACK_PX = 48
const ROW_CLASS = "[contain-intrinsic-size:auto_64px] [content-visibility:auto]"

const selectTranscript = (state: LiveThreadState) => state.thread.transcript

function isNearBottom(scroller: HTMLElement): boolean {
  return scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < BOTTOM_SLACK_PX
}

export function TranscriptList({ threadId }: { threadId: string }) {
  const { items, streaming, status } = useThreadSelector(threadId, selectTranscript)
  const hasEarlier = useWholeTranscript(threadId)
  const loadEarlier = useCallback(() => { void liveThread(threadId).loadEarlier() }, [threadId])
  return (
    <TranscriptThreadContext value={threadId}>
      <VisualOutputs>
        <TranscriptItems
          items={items} streaming={streaming} isRunning={status === "running"} onLoadEarlier={hasEarlier ? loadEarlier : undefined}
        />
      </VisualOutputs>
    </TranscriptThreadContext>
  )
}

interface TranscriptItemsProps {
  items: readonly ThreadItem[]
  streaming: ThreadItem | null | undefined
  isRunning: boolean
  /** Loads items older than `items`, which come in front of them; unset when there are none. */
  onLoadEarlier?: () => void
}

/** The scrolling items themselves, also for a transcript that is only read (a factory agent's session). */
export function TranscriptItems({ items, streaming, isRunning, onLoadEarlier }: TranscriptItemsProps) {
  /** Index of the first shown item once the reader scrolled up or asked for earlier ones, null while the newest page is followed. */
  const [heldFirstShown, setHeldFirstShown] = useState<number | null>(null)
  const [isAway, setIsAway] = useState(false)
  const scrollerRef = useRef<HTMLDivElement>(null)
  const listRef = useRef<HTMLOListElement>(null)
  const isFollowingRef = useRef(true)
  const earlierRef = useRef<HTMLButtonElement>(null)
  /** Distance from the content's end to the view's top before a page was put in front, to keep the reader's place: unlike the
   *  height added, it stays right when the browser's scroll anchoring moved the view already. */
  const placeBeforePrependRef = useRef<number | null>(null)

  const newestPageStart = Math.max(0, items.length - PAGE_SIZE)
  // Items loaded in front move the held index with them, so the shown rows stay the same. The effect below then shows a page
  // of them, but only to a reader who asked for them
  const firstId = items[0]?.itemId
  const [knownFirstId, setKnownFirstId] = useState(firstId)
  const [isLoadAsked, setIsLoadAsked] = useState(false)
  const [loadedSeq, setLoadedSeq] = useState(0)
  if (firstId !== knownFirstId) {
    const added = Math.max(0, items.findIndex((item) => item.itemId === knownFirstId))
    setKnownFirstId(firstId)
    if (isLoadAsked) {
      setIsLoadAsked(false)
      // All shown already: showing earlier ones would load a page nobody asked for
      const isAllShown = (heldFirstShown === null ? newestPageStart : heldFirstShown + added) === 0
      if (!isAllShown) setLoadedSeq(loadedSeq + 1)
    }
    setHeldFirstShown((held) => held === null ? null : held + added)
  }

  // Removed turns can shorten the transcript to before the held index
  const isHeld = heldFirstShown !== null && heldFirstShown < items.length
  const firstShown = isHeld ? heldFirstShown : newestPageStart
  const rows = useMemo(() => transcriptRows(items.slice(firstShown)), [items, firstShown])

  useLayoutEffect(() => {
    const scroller = scrollerRef.current
    if (!scroller) return
    const placeBeforePrepend = placeBeforePrependRef.current
    placeBeforePrependRef.current = null
    if (placeBeforePrepend !== null) scroller.scrollTop = scroller.scrollHeight - placeBeforePrepend
    else if (isFollowingRef.current) scroller.scrollTop = scroller.scrollHeight
  }, [items, streaming, firstShown])

  const trackReader = (scroller: HTMLElement) => {
    const wasFollowing = isFollowingRef.current
    const isFollowing = isNearBottom(scroller)
    isFollowingRef.current = isFollowing
    setIsAway(!isFollowing)
    if (!isFollowing) setHeldFirstShown((held) => held ?? firstShown)
    // Grouped steps can make a page shorter than the screen: "Show earlier" then leaves the reader at the bottom
    else if (!wasFollowing) setHeldFirstShown(null)
  }

  // Rows get their real height only once drawn, and the keyboard shrinks the view: both would leave the newest item behind
  useEffect(() => {
    const [scroller, list] = [scrollerRef.current, listRef.current]
    if (!scroller || !list || typeof ResizeObserver === "undefined") return
    const observer = new ResizeObserver(() => { if (isFollowingRef.current) scroller.scrollTop = scroller.scrollHeight })
    observer.observe(scroller)
    observer.observe(list)
    return () => observer.disconnect()
  }, [])

  // Ahead of need: read before the reader reaches the top
  useEffect(() => { if (isAway) onLoadEarlier?.() }, [isAway, onLoadEarlier])

  const showEarlier = () => {
    if (firstShown === 0) {
      setIsLoadAsked(true)
      onLoadEarlier?.()
      return
    }
    const scroller = scrollerRef.current
    placeBeforePrependRef.current = scroller && scroller.scrollHeight - scroller.scrollTop
    setHeldFirstShown(Math.max(0, firstShown - PAGE_SIZE))
  }

  const shownLoadRef = useRef(0)
  useEffect(() => {
    if (shownLoadRef.current === loadedSeq) return
    shownLoadRef.current = loadedSeq
    showEarlier()
  })

  const showEarlierNearTop = useEffectEvent(() => {
    // Only for a reader who scrolled up: on open the list stands at its top until it is first scrolled to the end
    if (!isFollowingRef.current && !isLoadAsked) showEarlier()
  })
  useEffect(() => {
    const [button, root] = [earlierRef.current, scrollerRef.current]
    if (!button || !root || typeof IntersectionObserver === "undefined") return
    const observer = new IntersectionObserver((entries) => {
      if (entries.at(-1)?.isIntersecting) showEarlierNearTop()
    }, { root, rootMargin: SHOW_EARLIER_ROOT_MARGIN })
    observer.observe(button)
    return () => observer.disconnect()
  }, [firstShown, isAway])

  const showLatest = () => {
    const scroller = scrollerRef.current
    if (scroller) scroller.scrollTop = scroller.scrollHeight
  }

  return (
    <div className="relative flex min-h-0 flex-1 flex-col">
      <div ref={scrollerRef} onScroll={(event) => trackReader(event.currentTarget)} className="min-h-0 flex-1 overflow-y-auto overscroll-contain">
        <ol ref={listRef} aria-label="Transcript" className="flex flex-col gap-2 px-4 py-3">
          {(firstShown > 0 || onLoadEarlier) && (
            <li>
              <button ref={earlierRef} type="button" onClick={showEarlier} className="min-h-11 w-full rounded-md text-sm text-ink-subtle active:bg-hover">
                Show earlier{firstShown > 0 && ` (${firstShown})`}
              </button>
            </li>
          )}
          {rows.map((row, index) => (
            <li key={row.key} className={ROW_CLASS}>
              {row.kind === "steps"
                ? <StepGroup steps={row.steps} isThreadRunning={isRunning} isLatest={isRunning && !streaming && index === rows.length - 1} />
                : <TranscriptItemView item={row.item} isThreadRunning={isRunning} />}
            </li>
          ))}
          {streaming && (
            <li key={streaming.itemId}>
              <TranscriptItemView item={streaming} isStreaming isThreadRunning={isRunning} />
            </li>
          )}
          {isRunning && !streaming && <li role="status" className="flex min-h-8 items-center gap-2 text-xs text-ink-faint"><StatusDot tone="active" />Working</li>}
        </ol>
      </div>
      {isAway && (
        <button type="button" aria-label="Go to the latest" onClick={showLatest}
          className="absolute bottom-2 left-1/2 flex h-11 w-11 -translate-x-1/2 items-center justify-center rounded-full border border-divider bg-surface-elevated text-ink shadow-[var(--shadow-md)] active:bg-hover">
          <ArrowDown className="h-4 w-4" aria-hidden="true" />
        </button>
      )}
    </div>
  )
}
