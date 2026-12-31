// The phone's scrolling transcript of one agent thread, smooth on thousands of items.
// - Shows the newest items and adds earlier ones as the reader nears the top, or by "Show earlier"
// - The first paint draws the newest rows that fill the screen, the rows above them follow by themselves right after it
// - Follows the bottom while the reader is there; scrolled up, what is being read stays put
"use client"

import { use, useCallback, useEffect, useEffectEvent, useLayoutEffect, useMemo, useRef, useState } from "react"
import { flushSync } from "react-dom"
import { ArrowDown } from "lucide-react"
import { VisualOutputs } from "@/components/content/VisualActions"
import { StatusDot } from "@/components/ui/StatusDot"
import { useThreadSelector, useWholeTranscript } from "@/features/threads/useThread"
import { liveThread, type LiveThreadState, type ThreadItem } from "@/lib/client"
import { cn } from "@/lib/utils"
import { useFollowBottom } from "../useFollowBottom"
import { ImageViewerContext, transcriptImages } from "./ImageViewer"
import { OpenImageContext, StepGroup, TranscriptItemView, TranscriptThreadContext } from "./transcriptParts"
import { transcriptRows } from "./transcriptRows"

const PAGE_SIZE = 200
// Ahead of the top, so that scrolling up continues into the earlier page
const SHOW_EARLIER_ROOT_MARGIN = "800px 0px 0px 0px"
/** Rows drawn at a time until the page is complete: few enough that scrolling and taps stay smooth in between. */
const ROWS_PER_STEP = 8
/** Matches no row, so none is left out. */
const NO_ROW_KEY = ""
const ROW_CLASS = "[contain-intrinsic-size:auto_64px]"
// Not before the page is complete: a row skipped off screen has no real height to tell whether the screen is full
const SKIPPED_OFF_SCREEN_CLASS = "[content-visibility:auto]"

const selectTranscript = (state: LiveThreadState) => state.thread.transcript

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

export function TranscriptItems({ items, streaming, isRunning, onLoadEarlier }: TranscriptItemsProps) {
  /** Index of the first shown item once the reader scrolled up or asked for earlier ones, null while the newest page is followed. */
  const [heldFirstShown, setHeldFirstShown] = useState<number | null>(null)
  const [isAway, setIsAway] = useState(false)
  const openViewer = use(ImageViewerContext)
  const openImage = useCallback((url: string) => openViewer?.(transcriptImages(items), url), [openViewer, items])
  const { scrollerRef, listRef, isFollowingRef, followBottom, isScrolledUp, trackReader } = useFollowBottom()
  const earlierRef = useRef<HTMLButtonElement>(null)
  // Measured from the content's end: unlike the height added, it stays right when the browser's scroll anchoring already
  // moved the view
  const placeBeforePrependRef = useRef<number | null>(null)

  const newestPageStart = Math.max(0, items.length - PAGE_SIZE)
  // Items loaded in front move the held index with them, so the shown rows stay the same. The effect below then shows a page
  // of them, but only to a reader who asked for them
  const firstId = items[0]?.itemId
  const [knownFirstId, setKnownFirstId] = useState(firstId)
  const [isLoadAsked, setIsLoadAsked] = useState(false)
  const [loadedSeq, setLoadedSeq] = useState(0)
  /** Key of the first drawn row, null before there are rows. A key, as items may arrive at both ends while the page is completed. */
  const [firstDrawnKey, setFirstDrawnKey] = useState<string | null>(null)
  if (firstId !== knownFirstId) {
    const added = Math.max(0, items.findIndex((item) => item.itemId === knownFirstId))
    setKnownFirstId(firstId)
    if (isLoadAsked) {
      setIsLoadAsked(false)
      setFirstDrawnKey(NO_ROW_KEY)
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

  const keyOfStep = (end: number) => rows[Math.max(0, end - ROWS_PER_STEP)].key
  if (firstDrawnKey === null && rows.length > 0) setFirstDrawnKey(keyOfStep(rows.length))
  const firstDrawn = Math.max(0, rows.findIndex((row) => row.key === firstDrawnKey))
  const isPageDrawn = firstDrawn === 0

  useLayoutEffect(() => {
    const scroller = scrollerRef.current
    if (!scroller) return
    const placeBeforePrepend = placeBeforePrependRef.current
    placeBeforePrependRef.current = null
    if (placeBeforePrepend !== null) scroller.scrollTop = scroller.scrollHeight - placeBeforePrepend
    else followBottom()
  }, [scrollerRef, followBottom, items, streaming, firstShown, firstDrawn])

  const keepPlace = () => {
    const scroller = scrollerRef.current
    placeBeforePrependRef.current = scroller && scroller.scrollHeight - scroller.scrollTop
  }

  const drawNextStep = useEffectEvent(() => {
    const scroller = scrollerRef.current
    // Rows added above would pull a reader who just begins to scroll up back to the end, again with every step
    if (scroller && isScrolledUp(scroller)) isFollowingRef.current = false
    // A following reader is taken to the end instead, past whatever grew since the last step
    if (!isFollowingRef.current) keepPlace()
    setFirstDrawnKey(keyOfStep(firstDrawn))
  })
  useLayoutEffect(() => {
    const [scroller, list] = [scrollerRef.current, listRef.current]
    if (isPageDrawn || !scroller || !list) return
    const isScreenFilled = list.scrollHeight >= scroller.clientHeight
    // Drawn before the paint
    if (!isScreenFilled) return drawNextStep()
    // The first frame paints what is drawn so far. Flushed, as a scroll between keeping the place and the render would be undone
    let frame = requestAnimationFrame(() => { frame = requestAnimationFrame(() => flushSync(drawNextStep)) })
    return () => cancelAnimationFrame(frame)
  }, [scrollerRef, listRef, isPageDrawn, firstDrawn])

  const holdPlace = (scroller: HTMLElement) => {
    const wasFollowing = isFollowingRef.current
    trackReader(scroller)
    const isFollowing = isFollowingRef.current
    setIsAway(!isFollowing)
    if (!isFollowing) setHeldFirstShown((held) => held ?? firstShown)
    // Grouped steps can make a page shorter than the screen: "Show earlier" then leaves the reader at the bottom
    else if (!wasFollowing) setHeldFirstShown(null)
  }

  // Ahead of need: read before the reader reaches the top
  useEffect(() => { if (isAway) onLoadEarlier?.() }, [isAway, onLoadEarlier])

  const showEarlier = () => {
    if (firstShown === 0) {
      setIsLoadAsked(true)
      onLoadEarlier?.()
      return
    }
    keepPlace()
    setFirstDrawnKey(NO_ROW_KEY)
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
  }, [scrollerRef, firstShown, isAway, isPageDrawn])

  const showLatest = () => {
    const scroller = scrollerRef.current
    if (scroller) scroller.scrollTop = scroller.scrollHeight
  }

  return (
    <OpenImageContext value={openImage}>
      <div className="relative flex min-h-0 flex-1 flex-col">
        <div ref={scrollerRef} onScroll={(event) => holdPlace(event.currentTarget)} className="min-h-0 flex-1 overflow-y-auto overscroll-contain">
          <ol ref={listRef} aria-label="Transcript" className="flex flex-col gap-2 px-4 py-3">
            {isPageDrawn && (firstShown > 0 || onLoadEarlier) && (
              <li>
                <button ref={earlierRef} type="button" onClick={showEarlier} className="min-h-11 w-full rounded-md text-sm text-ink-subtle active:bg-hover">
                  Show earlier{firstShown > 0 && ` (${firstShown})`}
                </button>
              </li>
            )}
            {rows.slice(firstDrawn).map((row, index) => (
              <li key={row.key} className={cn(ROW_CLASS, isPageDrawn && SKIPPED_OFF_SCREEN_CLASS)}>
                {row.kind === "steps"
                  ? <StepGroup steps={row.steps} isThreadRunning={isRunning} isLatest={isRunning && !streaming && firstDrawn + index === rows.length - 1} />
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
    </OpenImageContext>
  )
}
