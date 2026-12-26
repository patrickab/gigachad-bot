/**
 * The turns of a conversation as ticks at the pane's right edge, in place of a scrollbar: hovering shows a turn's own card scaled down, a click goes to it.
 * - Sits beside the scroller, not in it: the scroller's clip would cut it off. The host pane must be positioned (`relative`)
 * - The card is the column's own `ConversationTurnCard`: this file only scales, clips and places it. It takes up to half the rail's height, then scrolls on its own, and stays while the pointer is on it.
 *   A click on it goes to the turn too, except on its own controls. Edits are paused in it
 * - Pointer only, ticks hidden from assistive technology: Ctrl/Cmd+Up/Down moves over the same turns by keyboard
 * - Ticks share the height, so a pointer position maps to a turn however long the conversation is
 */
"use client"

import { useDeferredValue, useEffect, useMemo, useState, type MouseEvent, type ReactNode, type RefObject } from "react"
import { BARRIER_TOP } from "@/components/ui/top-bar/TopBarFit"
import { cn } from "@/lib/utils"
import { ConversationTurnCard } from "./ConversationTurnCard"
import { TurnEditsPaused } from "./TurnQuestion"

const MIN_TURNS = 3
const TICK_PX = 10
/** The turn read now is the last one that starts above this share of the view. */
const READING_LINE = 0.15
const CARD_SCALE = 0.7
/** What a click inside the card is for itself: controls, sortable headers, equations that copy. */
const CARD_CONTROLS = "a, button, summary, input, th, img, .katex"

/** The key of the turn being read, following the scroller. */
function useReadTurn(scroller: RefObject<HTMLDivElement | null>, lastKey: string | undefined): string | undefined {
  const [readKey, setReadKey] = useState(lastKey)
  useEffect(() => {
    const element = scroller.current
    if (!element) return
    let frame = 0
    const read = () => {
      frame = 0
      const atEnd = element.scrollHeight - element.scrollTop - element.clientHeight < 2
      const view = element.getBoundingClientRect()
      const line = view.top + view.height * READING_LINE
      const mounted = [...element.querySelectorAll("[data-chat-column] > [data-turn-key]")]
      const current = atEnd ? mounted.at(-1) : mounted.findLast((turn) => turn.getBoundingClientRect().top <= line) ?? mounted[0]
      setReadKey(current?.getAttribute("data-turn-key") ?? undefined)
    }
    const schedule = () => { frame ||= requestAnimationFrame(read) }
    schedule()
    element.addEventListener("scroll", schedule, { passive: true })
    return () => {
      element.removeEventListener("scroll", schedule)
      cancelAnimationFrame(frame)
    }
  }, [scroller, lastKey])
  return readKey
}

export function TurnRail<T extends { key: string; label: string }>({ turns, scroller, bottom = 0, columnWidth, renderBody, onJump, onEnter }: {
  turns: readonly T[]
  scroller: RefObject<HTMLDivElement | null>
  /** Height a floating composer covers. */
  bottom?: number
  /** The column's width, which the card's content is laid out at before scaling. */
  columnWidth: number
  /** An open turn's card content, the column's own. */
  renderBody: (turn: T, index: number, collapse: undefined) => ReactNode
  onJump: (key: string) => void
  /** The pointer came to the rail. */
  onEnter?: () => void
}) {
  const readKey = useReadTurn(scroller, turns.at(-1)?.key)
  /** `at`: the tick's place as a percentage of the rail's height. */
  const [hovered, setHovered] = useState<{ index: number; at: number } | null>(null)
  // Sweeping over many ticks moves the card at once, its content follows when there is time
  const cardIndex = useDeferredValue(hovered?.index)
  const shown = cardIndex === undefined ? undefined : turns[cardIndex]
  // Kept while the pointer sweeps on, so the card on show is not rendered again at every tick
  const card = useMemo(
    () => shown && <ConversationTurnCard label={shown.label} open content={renderBody(shown, cardIndex!, undefined)} />,
    [shown, cardIndex, renderBody],
  )
  if (turns.length < MIN_TURNS) return null

  const tickAt = (event: MouseEvent<HTMLElement>) => {
    const strip = event.currentTarget
    const rect = strip.getBoundingClientRect()
    const share = (event.clientY - rect.top) / Math.max(1, rect.height)
    const index = Math.max(0, Math.min(turns.length - 1, Math.floor(share * turns.length)))
    const y = strip.offsetTop + ((index + 0.5) / turns.length) * rect.height
    return { index, at: (100 * y) / Math.max(1, strip.parentElement!.offsetHeight) }
  }
  const jumpTo = (key: string) => {
    onJump(key)
    setHovered(null)
  }
  return (
    <div
      data-turn-rail
      className={cn("pointer-events-none absolute right-0 z-10 flex w-4 flex-col justify-center", BARRIER_TOP)}
      style={{ bottom: bottom + 16 }}
      onMouseEnter={onEnter}
      onMouseLeave={() => setHovered(null)}
    >
      <div
        aria-hidden
        className="pointer-events-auto flex min-h-0 cursor-pointer flex-col"
        style={{ height: turns.length * TICK_PX }}
        onMouseMove={(event) => {
          const next = tickAt(event)
          if (next.index !== hovered?.index) setHovered(next)
        }}
        // Keeps the composer's focus
        onMouseDown={(event) => event.preventDefault()}
        onClick={(event) => jumpTo(turns[tickAt(event).index].key)}
      >
        {turns.map(({ key }, index) => (
          <span key={key} className="flex min-h-0 flex-1 items-center justify-end pr-1">
            <span
              data-read={key === readKey || undefined}
              className={cn(
                "h-0.5 max-h-full rounded-full transition-[width,background-color] duration-100 motion-reduce:transition-none",
                index === hovered?.index ? "w-3 bg-ink" : key === readKey ? "w-3 bg-ink-muted" : "w-1.5 bg-divider-strong",
              )}
            />
          </span>
        ))}
      </div>
      {hovered && shown && (
        // Shifted up by the tick's own share: the card stays within the rail's height and always reaches the tick, so the pointer can move onto it
        <div
          className="pointer-events-auto absolute right-full flex max-h-[50%] max-w-[70vw] pr-1"
          style={{ top: `${hovered.at}%`, transform: `translateY(-${hovered.at}%)`, width: columnWidth * CARD_SCALE }}
        >
          <div
            key={shown.key}
            data-turn-rail-card
            // The opacity makes it a layer of its own: Chrome paints a stray strip beside a tall card otherwise
            className="min-w-0 flex-1 cursor-pointer overflow-y-auto opacity-[0.999] overscroll-contain border border-divider bg-paper shadow-[var(--shadow-lg)] [scrollbar-width:none]"
            style={{ borderRadius: `calc(var(--gc-turn-radius) * ${CARD_SCALE})` }}
            onClick={(event) => {
              const onControl = event.target instanceof Element && event.target.closest(CARD_CONTROLS)
              if (!onControl && window.getSelection()?.isCollapsed !== false) jumpTo(shown.key)
            }}
          >
            <TurnEditsPaused.Provider value>
              <div style={{ zoom: CARD_SCALE }} className="[&_.gc-turn]:m-0!">{card}</div>
            </TurnEditsPaused.Provider>
          </div>
        </div>
      )}
    </div>
  )
}
