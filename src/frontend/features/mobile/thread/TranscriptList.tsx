// The phone's scrolling transcript of one agent thread, smooth on thousands of items without a virtualization library.
// - Renders only the newest `PAGE_SIZE` items at first; "Show earlier" adds a page and keeps the reader's place
// - Rows skip layout and paint off screen (`content-visibility: auto`) and are memoized per item, so a streamed delta
//   re-renders the streaming row only
// - Consecutive tool calls and thoughts are one row (`StepGroup`): the phone shows what was said, the steps open on tap
// - Follows the bottom while the reader is there; scrolled up, new items do not move the view
// - Reads the transcript through `useThreadSelector`: it is the only part of the conversation that re-renders per delta
"use client"

import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react"
import { ArrowDown } from "lucide-react"
import { StatusDot } from "@/components/ui/StatusDot"
import { useThreadSelector } from "@/features/threads/useThread"
import type { LiveThreadState, ThreadItem } from "@/lib/client"
import { StepGroup, TranscriptItemView } from "./transcriptParts"
import { transcriptRows } from "./transcriptRows"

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
  return <TranscriptItems items={items} streaming={streaming} isRunning={status === "running"} />
}

interface TranscriptItemsProps {
  items: readonly ThreadItem[]
  streaming: ThreadItem | null | undefined
  isRunning: boolean
}

/** The scrolling items themselves, also for a transcript that is only read (a factory agent's session). */
export function TranscriptItems({ items, streaming, isRunning }: TranscriptItemsProps) {
  const [shownCount, setShownCount] = useState(PAGE_SIZE)
  const [isAway, setIsAway] = useState(false)
  const scrollerRef = useRef<HTMLDivElement>(null)
  const listRef = useRef<HTMLOListElement>(null)
  const isFollowingRef = useRef(true)
  /** The scroll height before "Show earlier" prepended a page, to keep the reader's place. */
  const heightBeforePrependRef = useRef<number | null>(null)

  const firstShown = Math.max(0, items.length - shownCount)
  const rows = useMemo(() => transcriptRows(items.slice(firstShown)), [items, firstShown])

  useLayoutEffect(() => {
    const scroller = scrollerRef.current
    if (!scroller) return
    const heightBeforePrepend = heightBeforePrependRef.current
    heightBeforePrependRef.current = null
    if (heightBeforePrepend !== null) scroller.scrollTop += scroller.scrollHeight - heightBeforePrepend
    else if (isFollowingRef.current) scroller.scrollTop = scroller.scrollHeight
  }, [items, streaming, shownCount])

  // Rows get their real height only once drawn, and the keyboard shrinks the view: both would leave the newest item behind
  useEffect(() => {
    const [scroller, list] = [scrollerRef.current, listRef.current]
    if (!scroller || !list || typeof ResizeObserver === "undefined") return
    const observer = new ResizeObserver(() => { if (isFollowingRef.current) scroller.scrollTop = scroller.scrollHeight })
    observer.observe(scroller)
    observer.observe(list)
    return () => observer.disconnect()
  }, [])

  const showEarlier = () => {
    heightBeforePrependRef.current = scrollerRef.current?.scrollHeight ?? null
    setShownCount((count) => count + PAGE_SIZE)
  }

  const noteScroll = (scroller: HTMLElement) => {
    isFollowingRef.current = isNearBottom(scroller)
    setIsAway(!isFollowingRef.current)
  }

  const showLatest = () => {
    const scroller = scrollerRef.current
    if (scroller) scroller.scrollTop = scroller.scrollHeight
  }

  return (
    <div className="relative flex min-h-0 flex-1 flex-col">
      <div ref={scrollerRef} onScroll={(event) => noteScroll(event.currentTarget)} className="min-h-0 flex-1 overflow-y-auto overscroll-contain">
        <ol ref={listRef} aria-label="Transcript" className="flex flex-col gap-2 px-4 py-3">
          {firstShown > 0 && (
            <li>
              <button type="button" onClick={showEarlier} className="min-h-11 w-full rounded-md text-sm text-ink-subtle active:bg-hover">
                Show earlier ({firstShown})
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
