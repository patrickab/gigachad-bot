// The phone's scrolling transcript of one agent thread, smooth on thousands of items without a virtualization library.
// - Renders only the newest `PAGE_SIZE` items at first; "Show earlier" adds a page and keeps the reader's place
// - Rows skip layout and paint off screen (`content-visibility: auto`) and are memoized per item, so a streamed delta
//   re-renders the streaming row only
// - Follows the bottom while the reader is there; scrolled up, new items do not move the view
// - Reads the transcript through `useThreadSelector`: it is the only part of the conversation that re-renders per delta
"use client"

import { useLayoutEffect, useRef, useState } from "react"
import { useThreadSelector } from "@/features/threads/useThread"
import type { LiveThreadState } from "@/lib/client"
import { TranscriptItemView } from "./transcriptParts"

const PAGE_SIZE = 200
/** How close to the bottom (px) still counts as reading the newest item. */
const BOTTOM_SLACK_PX = 48
const ROW_CLASS = "[contain-intrinsic-size:auto_64px] [content-visibility:auto]"

const selectTranscript = (state: LiveThreadState) => state.thread.transcript

function isNearBottom(scroller: HTMLElement): boolean {
  return scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < BOTTOM_SLACK_PX
}

export function TranscriptList({ threadId }: { threadId: string }) {
  const { items, streaming, status } = useThreadSelector(threadId, selectTranscript)
  const [shownCount, setShownCount] = useState(PAGE_SIZE)
  const scrollerRef = useRef<HTMLDivElement>(null)
  const isFollowingRef = useRef(true)
  /** The scroll height before "Show earlier" prepended a page, to keep the reader's place. */
  const heightBeforePrependRef = useRef<number | null>(null)

  const firstShown = Math.max(0, items.length - shownCount)
  const shownItems = items.slice(firstShown)
  const isThreadRunning = status === "running"

  useLayoutEffect(() => {
    const scroller = scrollerRef.current
    if (!scroller) return
    const heightBeforePrepend = heightBeforePrependRef.current
    heightBeforePrependRef.current = null
    if (heightBeforePrepend !== null) scroller.scrollTop += scroller.scrollHeight - heightBeforePrepend
    else if (isFollowingRef.current) scroller.scrollTop = scroller.scrollHeight
  }, [items, streaming, shownCount])

  const showEarlier = () => {
    heightBeforePrependRef.current = scrollerRef.current?.scrollHeight ?? null
    setShownCount((count) => count + PAGE_SIZE)
  }

  return (
    <div
      ref={scrollerRef}
      onScroll={(event) => { isFollowingRef.current = isNearBottom(event.currentTarget) }}
      className="min-h-0 flex-1 overflow-y-auto overscroll-contain"
    >
      <ol aria-label="Transcript" className="flex flex-col gap-2 px-3 py-3">
        {firstShown > 0 && (
          <li>
            <button type="button" onClick={showEarlier} className="min-h-11 w-full rounded-md text-sm text-ink-subtle active:bg-hover">
              Show earlier ({firstShown})
            </button>
          </li>
        )}
        {shownItems.map((item) => (
          <li key={item.itemId} className={ROW_CLASS}>
            <TranscriptItemView item={item} isThreadRunning={isThreadRunning} />
          </li>
        ))}
        {streaming && (
          <li key={streaming.itemId}>
            <TranscriptItemView item={streaming} isStreaming isThreadRunning={isThreadRunning} />
          </li>
        )}
      </ol>
    </div>
  )
}
